//! `ollm key`

use std::path::Path;

use base64::{Engine, engine::general_purpose::URL_SAFE_NO_PAD};

use super::{Key, Scope, change, hash, read};
use crate::{Result, now, print};

const DAY: u64 = 24 * 60 * 60;

/// Makes a key, and shows it once.
pub fn add(file: &Path, name: &str, scopes: &[Scope], expires: Option<u64>) -> Result {
    let is_good = |byte: u8| byte.is_ascii_alphanumeric() || b"-_.".contains(&byte);
    if name.is_empty() || name.len() > 64 || !name.bytes().all(is_good) {
        return Err("a name has up to 64 letters, digits, and - _ . between them".into());
    }
    let mut random = [0; 32];
    getrandom::fill(&mut random).map_err(|error| format!("no random numbers: {error}"))?;
    let secret = format!("sk-ollm-{}", URL_SAFE_NO_PAD.encode(random));
    let created_at = now();
    let key = Key {
        name: name.into(),
        hash: hash(&secret),
        ending: secret[secret.len() - 4..].into(),
        scopes: scopes.iter().map(|scope| scope.as_str().into()).collect(),
        created_at,
        expires_at: expires.map(|time| created_at + time),
    };
    change(file, |keys| {
        if keys.iter().any(|key| key.name == name) {
            return Err(
                format!("there is a key `{name}` already. `ollm key rm` deletes it").into(),
            );
        }
        keys.push(key);
        Ok(())
    })?;
    eprintln!("This is the only time that the key is shown:");
    print(&format!("{secret}\n"))
}

pub fn list(file: &Path) -> Result {
    let keys = read(file)?;
    if keys.is_empty() {
        eprintln!("There are no keys yet. `ollm key add NAME` makes one.");
        return Ok(());
    }
    let now = now();
    let rows = keys.iter().map(|key| {
        let expires = match key.expires_at {
            None => "never".into(),
            Some(_) if key.is_expired(now) => "expired".into(),
            Some(end) => match (end - now).div_ceil(DAY) {
                1 => "in 1 day".into(),
                days => format!("in {days} days"),
            },
        };
        let hint = format!("sk-ollm-...{}", key.ending);
        [key.name.clone(), hint, key.scopes.join(","), expires]
    });
    let titles = ["NAME", "KEY", "SCOPES", "EXPIRES"].map(str::to_owned);
    let rows: Vec<_> = [titles].into_iter().chain(rows).collect();
    let width = |column: usize| rows.iter().map(|row| row[column].len()).max().unwrap_or(0);
    let widths = [0, 1, 2].map(width);
    let lines = rows.iter().map(|[name, key, scopes, expires]| {
        let [a, b, c] = widths;
        format!("{name:<a$}  {key:<b$}  {scopes:<c$}  {expires}\n")
    });
    print(&lines.collect::<String>())
}

pub fn remove(file: &Path, name: &str) -> Result {
    change(file, |keys| {
        let before = keys.len();
        keys.retain(|key| key.name != name);
        if keys.len() == before {
            return Err(format!("there is no key `{name}`. `ollm key list` shows them").into());
        }
        Ok(())
    })?;
    eprintln!("The key `{name}` does not work anymore.");
    Ok(())
}

/// A time such as `90d`, in seconds
pub fn time(text: &str) -> Result<u64, String> {
    let wrong = || "this has to be a time such as 12h, 90d or 1y".to_owned();
    let unit = match text.chars().last() {
        Some('h') => 60 * 60,
        Some('d') => DAY,
        Some('w') => 7 * DAY,
        Some('y') => 365 * DAY,
        _ => return Err(wrong()),
    };
    match text[..text.len() - 1].parse::<u64>() {
        Ok(count @ 1..=100_000) => Ok(count * unit),
        _ => Err(wrong()),
    }
}

pub fn scope(text: &str) -> Result<Scope, String> {
    Scope::from_name(text).ok_or_else(|| {
        let names = Scope::EVERY.map(Scope::as_str).join(", ");
        format!("there are only these: {names}")
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_times() {
        assert_eq!(time("12h"), Ok(12 * 60 * 60));
        assert_eq!(time("90d"), Ok(90 * DAY));
        for text in ["", "d", "0d", "90", "-1d", "1.5d", "9999999999999d", "90é"] {
            assert!(time(text).is_err(), "{text}");
        }
    }
}
