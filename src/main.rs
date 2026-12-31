//! LapseCraft Windows technical validation CLI.
mod color;
mod decode;
mod dng;
mod sequence;
mod timeline;

use anyhow::{Result, bail};
use sha2::{Digest, Sha256};
use std::{env, path::Path};

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn main() -> Result<()> {
    let args = env::args_os().skip(1).collect::<Vec<_>>();
    match args.as_slice() {
        [cmd, source] if cmd == "scan" => sequence::scan(Path::new(source)),
        [cmd, path] if cmd == "map" => {
            let timeline = serde_json::from_slice(&std::fs::read(path)?)?;
            println!("{}", serde_json::to_string(&timeline::sample(timeline)?)?);
            Ok(())
        }
        [cmd, source, recipe, target, extra @ ..] if cmd == "render" => {
            let limit = match extra {
                [] => None,
                [flag, n] if flag == "--stop-after" => Some(n.to_string_lossy().parse()?),
                _ => bail!("expected --stop-after N"),
            };
            sequence::render(
                Path::new(source),
                Path::new(recipe),
                Path::new(target),
                limit,
            )
        }
        _ => bail!(
            "lapsecraft-lab scan DIR | render DIR RECIPE.json OUTPUT [--stop-after N] | map TIMELINE.json"
        ),
    }
}
