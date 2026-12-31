//! HTTPS

use std::{
    fs,
    path::{Path, PathBuf},
    time::Duration,
};

use axum_server::tls_rustls::RustlsConfig;

use crate::Result;

/// How often to look for a new certificate
const LOOK: Duration = Duration::from_secs(60);

/// A certificate and its key, from two PEM files
pub struct Certificate {
    paths: [PathBuf; 2],
    contents: [Vec<u8>; 2],
    pub config: RustlsConfig,
}

impl Certificate {
    pub async fn open(certificate: &Path, key: &Path) -> Result<Self> {
        let paths = [certificate, key].map(Path::to_owned);
        let contents = read(&paths)?;
        let [first, second] = contents.clone();
        let config = RustlsConfig::from_pem(first, second).await;
        let wrong = |error| {
            let [certificate, key] = [certificate, key].map(Path::display);
            format!("cannot use the certificate {certificate} with the key {key}: {error}")
        };
        Ok(Self {
            config: config.map_err(wrong)?,
            paths,
            contents,
        })
    }

    /// Uses new files from now on. New connections get the new certificate.
    pub async fn watch(mut self) {
        loop {
            tokio::time::sleep(LOOK).await;
            match self.update().await {
                Ok(true) => eprintln!("There is a new certificate"),
                Ok(false) => {}
                Err(error) => {
                    eprintln!("error: {error}. The old certificate is still in use");
                }
            }
        }
    }

    /// Whether something has changed. An error comes only once for the same files.
    async fn update(&mut self) -> Result<bool> {
        let contents = read(&self.paths)?;
        if contents == self.contents {
            return Ok(false);
        }
        self.contents = contents;
        let [certificate, key] = self.contents.clone();
        let result = self.config.reload_from_pem(certificate, key).await;
        result.map_err(|error| format!("cannot use the new certificate: {error}"))?;
        Ok(true)
    }
}

fn read(paths: &[PathBuf; 2]) -> Result<[Vec<u8>; 2]> {
    let read = |path: &PathBuf| {
        fs::read(path).map_err(|error| format!("cannot read {}: {error}", path.display()))
    };
    Ok([read(&paths[0])?, read(&paths[1])?])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn takes_only_new_certificates_that_work() {
        let folder = tempfile::tempdir().unwrap();
        let paths = ["cert.pem", "key.pem"].map(|name| folder.path().join(name));
        let write = || {
            let made = rcgen::generate_simple_self_signed(["localhost".to_owned()]).unwrap();
            fs::write(&paths[0], made.cert.pem()).unwrap();
            fs::write(&paths[1], made.signing_key.serialize_pem()).unwrap();
        };
        write();
        let mut certificate = Certificate::open(&paths[0], &paths[1]).await.unwrap();
        let inner = |certificate: &Certificate| certificate.config.get_inner();
        let first = inner(&certificate);
        assert!(!certificate.update().await.unwrap());

        fs::write(&paths[0], "nothing").unwrap();
        assert!(certificate.update().await.is_err());
        assert!(!certificate.update().await.unwrap());
        assert!(std::sync::Arc::ptr_eq(&first, &inner(&certificate)));
        write();
        assert!(certificate.update().await.unwrap());
        assert!(!std::sync::Arc::ptr_eq(&first, &inner(&certificate)));

        fs::write(&paths[1], "nothing").unwrap();
        let error = Certificate::open(&paths[0], &paths[1]).await.err().unwrap();
        assert!(error.to_string().contains("key.pem"));
    }
}
