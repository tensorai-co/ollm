//! `ollm bench`

use std::{
    io::{IsTerminal, stderr},
    time::{Duration, Instant},
};

use llm::{Engine, Model, Request, nn::Device};
use serde_json::{Value, json};
use tokio::{runtime::Runtime, task::JoinSet};

use crate::{
    Result,
    catalog::Choice,
    cli::BenchArgs,
    open::{self, gigabytes, has_cublaslt, total_memory},
};

/// Short runs vary more, so each load repeats this often, or until it took long enough.
const ROUNDS: usize = 3;
const LONG_ENOUGH: Duration = Duration::from_secs(8);
/// How many prompts to read at once to measure the speed of reading
const PROMPTS: usize = 32;

pub fn bench(args: BenchArgs) -> Result {
    if args
        .price_per_hour
        .is_some_and(|price| !(price >= 0.0 && price.is_finite()))
    {
        return Err("--price-per-hour has to be a number from 0 on".into());
    }
    let device = open::device(args.place.device.as_deref())?;
    let choice = open::choose(args.model.as_deref(), &device)?;
    eprintln!("{} on {}", choice.name(), device.name());
    let folder = open::prepare(&choice, &device, &args.place)?;
    let start = Instant::now();
    let model = open::load(&folder, &device, &args.place)?;
    let opened = start.elapsed();

    let bench = Bench::new(&model, args.input_tokens, args.output_tokens)?;
    let mut at_once = args.concurrency;
    if at_once.is_empty() {
        at_once = [1, 8, 64, 256].map(|count| count.min(bench.most)).into();
        at_once.dedup();
    } else if at_once.iter().any(|&count| count > bench.most) {
        eprintln!(
            "Only {} of these requests fit at once. Others wait.",
            bench.most
        );
    }

    bench.say("Warming up");
    let warm = Shape {
        input: 64.min(bench.shape.input),
        output: 16.min(bench.shape.output),
    };
    bench.round(8.min(bench.most), warm, 1000)?;
    bench.say("Reading prompts");
    let prompts = PROMPTS.min(bench.most);
    let read = bench.load(
        prompts,
        Shape {
            output: 1,
            ..bench.shape
        },
    )?;
    let mut loads = Vec::new();
    for count in at_once {
        bench.say(&format!("{count} at once"));
        loads.push(bench.load(count, bench.shape)?);
    }
    bench.say("");

    let report = Report {
        choice: &choice,
        device: &device,
        model: &model,
        opened,
        shape: bench.shape,
        read: read.input_speed(),
        write: loads
            .iter()
            .filter_map(Load::write_speed)
            .max_by(f64::total_cmp),
        loads,
        price: args.price_per_hour,
    };
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report.json())?);
    } else {
        print!("{}", report.text());
    }
    Ok(())
}

/// How many tokens a request reads and writes
#[derive(Clone, Copy)]
struct Shape {
    input: usize,
    output: usize,
}

struct Bench {
    engine: Engine,
    runtime: Runtime,
    vocabulary: usize,
    shape: Shape,
    /// How many requests of this shape run at once
    most: usize,
}

impl Bench {
    fn new(model: &Model, input: usize, output: usize) -> Result<Self> {
        let engine = model.engine().clone();
        // The cache is handed out in pages.
        let size = (input + output).next_multiple_of(64);
        let most = (engine.cache_tokens() / size).min(engine.requests_at_once());
        if most == 0 {
            let room = engine.cache_tokens();
            return Err(format!(
                "a request needs {size} tokens, but there is only room for {room}"
            )
            .into());
        }
        Ok(Self {
            engine,
            runtime: Runtime::new()?,
            vocabulary: model.tokenizer().vocab_size(),
            shape: Shape { input, output },
            most,
        })
    }

    /// Shows what happens, and removes the line at the end.
    fn say(&self, what: &str) {
        match (stderr().is_terminal(), what) {
            (true, _) => eprint!("\r{what}\x1b[K"),
            (false, "") => {}
            (false, _) => eprintln!("{what}"),
        }
    }

    fn load(&self, count: usize, shape: Shape) -> Result<Load> {
        let start = Instant::now();
        let mut rounds = Vec::new();
        while rounds.is_empty() || (rounds.len() < ROUNDS && start.elapsed() < LONG_ENOUGH) {
            rounds.push(self.round(count, shape, rounds.len())?);
        }
        Ok(Load {
            count,
            shape,
            rounds,
        })
    }

    /// Starts all requests at the same time, and waits for the last one.
    fn round(&self, count: usize, shape: Shape, round: usize) -> Result<Round> {
        let prompts: Vec<_> = (0..count)
            .map(|request| self.prompt(shape.input, round * count + request))
            .collect();
        self.runtime.block_on(async {
            let start = Instant::now();
            let mut running = JoinSet::new();
            for prompt in prompts {
                // Without stop tokens, every request writes the same number.
                let request = Request::new(prompt).max_tokens(shape.output);
                let mut tokens = self.engine.generate(request)?;
                running.spawn(async move {
                    let mut times = Vec::with_capacity(shape.output);
                    while let Some(token) = tokens.recv().await {
                        token?;
                        times.push(start.elapsed().as_secs_f64());
                    }
                    Ok::<_, llm::Error>(times)
                });
            }
            let mut requests = Vec::with_capacity(count);
            while let Some(times) = running.join_next().await {
                let times = times??;
                if times.len() != shape.output {
                    let most = shape.input + times.len();
                    return Err(format!("the model ends after {most} tokens").into());
                }
                requests.push(times);
            }
            Ok(Round { requests })
        })
    }

    /// Tokens without a meaning. All prompts are different, so that nothing can be reused.
    fn prompt(&self, length: usize, seed: usize) -> Vec<u32> {
        // Control tokens are usually at the start or at the end.
        let (first, count) = (self.vocabulary / 8, (self.vocabulary / 2).max(1));
        let mut state = seed as u64;
        let tokens = (0..length).map(|_| {
            // SplitMix64
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut value = state;
            value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            value ^= value >> 31;
            (first + (value % count as u64) as usize) as u32
        });
        tokens.collect()
    }
}

/// Requests that started together. For each one, the seconds until each of its tokens
struct Round {
    requests: Vec<Vec<f64>>,
}

impl Round {
    fn seconds(&self) -> f64 {
        self.requests
            .iter()
            .map(|times| last(times))
            .fold(0.0, f64::max)
    }

    /// The tokens and the seconds while all requests were writing. Before, some were
    /// still reading, and afterwards some had ended.
    fn only_writing(&self) -> (usize, f64) {
        let start = self
            .requests
            .iter()
            .map(|times| times[0])
            .fold(0.0, f64::max);
        let end = self
            .requests
            .iter()
            .map(|times| last(times))
            .fold(f64::INFINITY, f64::min);
        let times = self.requests.iter().flatten();
        let count = times.filter(|&&time| time > start && time <= end).count();
        (count, (end - start).max(0.0))
    }
}

fn last(times: &[f64]) -> f64 {
    times.last().copied().unwrap_or_default()
}

/// Several rounds with the same number of requests
struct Load {
    count: usize,
    shape: Shape,
    rounds: Vec<Round>,
}

impl Load {
    fn seconds(&self) -> f64 {
        self.rounds.iter().map(Round::seconds).sum()
    }

    fn requests(&self) -> impl Iterator<Item = &Vec<f64>> {
        self.rounds.iter().flat_map(|round| &round.requests)
    }

    fn request_speed(&self) -> f64 {
        self.requests().count() as f64 / self.seconds()
    }

    fn input_speed(&self) -> f64 {
        self.request_speed() * self.shape.input as f64
    }

    fn output_speed(&self) -> f64 {
        self.request_speed() * self.shape.output as f64
    }

    /// The speed of writing alone, without the time for prompts. With few new tokens, or if
    /// requests wait for others, there may be no time when all of them write.
    fn write_speed(&self) -> Option<f64> {
        let parts = self.rounds.iter().map(Round::only_writing);
        let (tokens, seconds) = parts.fold((0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
        // Fewer are too few to measure.
        (tokens >= self.requests().count() && seconds > 0.0).then_some(tokens as f64 / seconds)
    }

    /// Seconds from the start to the first token (TTFT)
    fn first(&self) -> Spread {
        Spread::new(self.requests().map(|times| times[0]))
    }

    /// Seconds for each token after the first one (TPOT)
    fn next(&self) -> Spread {
        let each = |times: &Vec<f64>| (last(times) - times[0]) / (times.len() - 1).max(1) as f64;
        Spread::new(self.requests().map(each))
    }

    /// Seconds between two tokens (ITL)
    fn gaps(&self) -> Spread {
        let pairs = self.requests().flat_map(|times| times.windows(2));
        Spread::new(pairs.map(|pair| pair[1] - pair[0]))
    }

    /// Seconds for the whole answer (E2E)
    fn whole(&self) -> Spread {
        Spread::new(self.requests().map(|times| last(times)))
    }
}

/// What is typical, and what 99% of all values stay below
#[derive(Debug, PartialEq)]
struct Spread {
    median: f64,
    p99: f64,
}

impl Spread {
    fn new(values: impl Iterator<Item = f64>) -> Self {
        let mut values: Vec<_> = values.collect();
        values.sort_by(f64::total_cmp);
        let at = |share: f64| {
            let rank = (share * values.len() as f64).ceil() as usize;
            values
                .get(rank.saturating_sub(1))
                .copied()
                .unwrap_or_default()
        };
        Self {
            median: at(0.5),
            p99: at(0.99),
        }
    }

    fn json(&self) -> Value {
        json!({"median": round(self.median * 1e3), "p99": round(self.p99 * 1e3)})
    }
}

fn round(value: f64) -> f64 {
    (value * 1e3).round() / 1e3
}

struct Report<'a> {
    choice: &'a Choice,
    device: &'a Device,
    model: &'a Model,
    opened: Duration,
    shape: Shape,
    /// The most tokens per second, only reading and only writing
    read: f64,
    write: Option<f64>,
    loads: Vec<Load>,
    price: Option<f64>,
}

impl Report<'_> {
    /// Dollars for a million tokens
    fn cost(&self, speed: f64) -> Option<f64> {
        self.price.map(|price| price / 3600.0 * 1e6 / speed)
    }

    fn text(&self) -> String {
        let mut about = format!("ollm {}", env!("CARGO_PKG_VERSION"));
        if let Some(memory) = total_memory(self.device) {
            about += &format!(", {} of memory", gigabytes(memory));
        }
        about += match has_cublaslt(self.device) {
            Some(true) => ", with cuBLASLt",
            Some(false) => ", without cuBLASLt",
            None => "",
        };
        let Shape { input, output } = self.shape;
        let mut text = format!(
            "{} on {}\n{about}\nOpened in {:.1} s, with room for {} tokens\n\n\
             Each request reads {} tokens and writes {}. All start at the same time.\n\n",
            self.choice.name(),
            self.device.name(),
            self.opened.as_secs_f64(),
            number(self.model.engine().cache_tokens() as f64),
            number(input as f64),
            number(output as f64),
        );
        let rows = self.loads.iter().map(|load| {
            let first = load.first();
            vec![
                load.count.to_string(),
                number(load.output_speed()),
                number(load.input_speed() + load.output_speed()),
                number(1.0 / load.next().median),
                time(first.median),
                time(first.p99),
                time(load.whole().median),
            ]
        });
        let head = [
            "Requests at once",
            "Output tokens/s",
            "Total tokens/s",
            "Tokens/s for each",
            "First token",
            "99% within",
            "Whole answer",
        ];
        text += &table(&head, rows);
        let row = |name: &str, speed: Option<f64>| {
            let or_none = |cell: Option<String>| cell.unwrap_or_else(|| "-".into());
            let cost = speed.and_then(|speed| self.cost(speed));
            let mut row = vec![
                name.into(),
                or_none(speed.map(number)),
                or_none(speed.map(|speed| time(1e6 / speed))),
            ];
            if self.price.is_some() {
                row.push(or_none(cost.map(|cost| format!("${cost:.4}"))));
            }
            row
        };
        let head = ["1M tokens", "Best tokens/s", "Time", "Cost"];
        let head = &head[..if self.price.is_some() { 4 } else { 3 }];
        let rows = [row("Input", Some(self.read)), row("Output", self.write)];
        text += "\n";
        text += &table(head, rows.into_iter());
        if self.write.is_none() {
            text += "\nThe requests never wrote all at once. For the output, use more \
                     --output-tokens or a lower --concurrency.\n";
        }
        text
    }

    fn json(&self) -> Value {
        let address = match self.choice {
            Choice::Listed(entry) => Some(&entry.address),
            _ => None,
        };
        let million = |speed: f64| {
            json!({
                "tokens_per_second": round(speed), "seconds_per_million": round(1e6 / speed),
                "dollars_per_million": self.cost(speed),
            })
        };
        let loads = self.loads.iter().map(|load| {
            json!({
                "concurrency": load.count, "requests": load.requests().count(),
                "seconds": round(load.seconds()),
                "requests_per_second": round(load.request_speed()),
                "input_tokens_per_second": round(load.input_speed()),
                "output_tokens_per_second": round(load.output_speed()),
                "ttft_ms": load.first().json(), "tpot_ms": load.next().json(),
                "itl_ms": load.gaps().json(), "e2e_ms": load.whole().json(),
            })
        });
        json!({
            "ollm": env!("CARGO_PKG_VERSION"),
            "model": self.choice.name(), "address": address,
            "device": self.device.name(), "arch": self.device.arch(),
            "memory_bytes": total_memory(self.device), "cublaslt": has_cublaslt(self.device),
            "open_seconds": round(self.opened.as_secs_f64()),
            "cache_tokens": self.model.engine().cache_tokens(),
            "input_tokens": self.shape.input, "output_tokens": self.shape.output,
            "price_per_hour": self.price,
            "input": million(self.read), "output": self.write.map(million),
            "loads": loads.collect::<Vec<_>>(),
        })
    }
}

/// A table that looks right in a terminal, on GitHub and in a chat.
fn table(head: &[&str], rows: impl Iterator<Item = Vec<String>>) -> String {
    let head = head.iter().map(|&name| name.to_owned()).collect();
    let mut lines: Vec<Vec<String>> = [head].into_iter().chain(rows).collect();
    let widths: Vec<_> = (0..lines[0].len())
        .map(|column| {
            lines
                .iter()
                .map(|line| line[column].len())
                .max()
                .unwrap_or(0)
        })
        .collect();
    let ruler = widths.iter().map(|width| "-".repeat(width - 1) + ":");
    lines.insert(1, ruler.collect());
    let lines = lines.iter().map(|line| {
        let cells = line.iter().zip(&widths);
        let cells: Vec<_> = cells
            .map(|(cell, &width)| format!("{cell:>width$}"))
            .collect();
        format!("| {} |\n", cells.join(" | "))
    });
    lines.collect()
}

/// With commas, and with one digit after the point if it is small
fn number(value: f64) -> String {
    if value < 100.0 && value.fract() != 0.0 {
        return format!("{value:.1}");
    }
    let digits = format!("{value:.0}");
    let mut text = String::new();
    for (index, digit) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index).is_multiple_of(3) {
            text.push(',');
        }
        text.push(digit);
    }
    text
}

fn time(seconds: f64) -> String {
    match seconds {
        ..1.0 => format!("{:.0} ms", seconds * 1e3),
        ..100.0 => format!("{seconds:.1} s"),
        ..6000.0 => format!(
            "{:.0} min {:02.0} s",
            (seconds / 60.0).floor(),
            (seconds % 60.0).floor()
        ),
        _ => format!("{:.1} h", seconds / 3600.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn measures_a_round() {
        // Two requests. Both write from 2 to 4 seconds: 2 tokens and 1 token.
        let requests = vec![vec![1.0, 3.0, 4.0], vec![2.0, 4.0, 6.0]];
        let round = Round { requests };
        assert_eq!(round.seconds(), 6.0);
        assert_eq!(round.only_writing(), (3, 2.0));
        let shape = Shape {
            input: 12,
            output: 3,
        };
        let load = Load {
            count: 2,
            shape,
            rounds: vec![round],
        };
        assert_eq!(load.input_speed(), 4.0);
        assert_eq!(load.output_speed(), 1.0);
        assert_eq!(load.write_speed(), Some(1.5));
        assert_eq!(
            load.first(),
            Spread {
                median: 1.0,
                p99: 2.0
            }
        );
        assert_eq!(
            load.next(),
            Spread {
                median: 1.5,
                p99: 2.0
            }
        );
        assert_eq!(
            load.gaps(),
            Spread {
                median: 2.0,
                p99: 2.0
            }
        );
        assert_eq!(
            load.whole(),
            Spread {
                median: 4.0,
                p99: 6.0
            }
        );
    }

    #[test]
    fn few_tokens_leave_no_time_with_all_requests() {
        let round = Round {
            requests: vec![vec![1.0, 2.0], vec![3.0, 4.0]],
        };
        let shape = Shape {
            input: 1,
            output: 2,
        };
        let load = Load {
            count: 2,
            shape,
            rounds: vec![round],
        };
        assert_eq!(load.write_speed(), None);
    }

    #[test]
    fn percentiles() {
        let spread = Spread::new((1..=100).rev().map(f64::from));
        assert_eq!(
            spread,
            Spread {
                median: 50.0,
                p99: 99.0
            }
        );
        assert_eq!(
            Spread::new([7.0].into_iter()),
            Spread {
                median: 7.0,
                p99: 7.0
            }
        );
    }

    #[test]
    fn readable_numbers() {
        assert_eq!(number(1_234_567.8), "1,234,568");
        assert_eq!(number(999.6), "1,000");
        assert_eq!(number(12.34), "12.3");
        assert_eq!(number(8.0), "8");
        assert_eq!(time(0.0123), "12 ms");
        assert_eq!(time(12.34), "12.3 s");
        assert_eq!(time(600.0), "10 min 00 s");
        assert_eq!(time(7200.0), "2.0 h");
    }
}
