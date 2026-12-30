//! `ollm info`

use llm::{hf, nn::Device};

use crate::{
    Result,
    catalog::MODELS,
    describe,
    open::{gigabytes, has_cublaslt},
};

pub fn info() -> Result {
    println!("ollm      {}", env!("CARGO_PKG_VERSION"));
    let mut index = 0;
    loop {
        let device = match Device::cuda(index) {
            Ok(device) => device,
            Err(error) if index == 0 => {
                println!("GPU       none ({})", describe(&error));
                break;
            }
            Err(_) => break,
        };
        println!("cuda:{index}    {} ({})", device.name(), device.arch());
        if let Some(memory) = device.memory()? {
            let (free, total) = (memory.free as u64, memory.total as u64);
            println!("          {} of {} free", gigabytes(free), gigabytes(total));
        }
        if index == 0 {
            let found = if has_cublaslt(&device) == Some(true) {
                "found"
            } else {
                "not found, only needed for more speed"
            };
            println!("cuBLASLt  {found}");
        }
        index += 1;
    }
    let here = MODELS.iter().filter(|entry| entry.is_here()).count();
    let folder = hf::options().folder()?;
    println!("models    {} ({here} from `ollm list`)", folder.display());
    Ok(())
}
