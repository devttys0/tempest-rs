//! Named capture/tuning profiles, persisted as TOML.
//!
//! A [`Profile`] bundles the reusable knobs for one target (SDR tuning + timing +
//! display) so a user can recall "Wyze Cam Pan v2 @ 893 MHz" instead of retyping every
//! field. Profiles live in a [`ProfileStore`] saved to a TOML file (see [`default_path`]).
//! Every field is optional: a profile overrides only what it sets, leaving the rest to
//! auto-detection and defaults.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// One named set of overrides for a capture target.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Profile {
    /// Unique, user-facing name (the lookup key).
    pub name: String,
    /// Optional free-text note (antenna, gain rationale, scene, ...).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,

    // --- Live SDR tuning ---
    /// SoapySDR device argument string (e.g. `"driver=sdrplay"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub center_freq: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sample_rate: Option<f64>,
    /// Manual gain in dB; `None` means hardware AGC.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gain: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub antenna: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bandwidth: Option<f64>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub bias_tee: bool,

    // --- Timing overrides ---
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub line_rate: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,

    // --- Display / playback ---
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub persistence: Option<f32>,
    // (A former `lock_bw` field is ignored when older profile files are loaded.)
}

impl Profile {
    /// A profile with just a name; fill fields as needed.
    pub fn named(name: impl Into<String>) -> Self {
        Profile {
            name: name.into(),
            ..Default::default()
        }
    }
}

/// A collection of named profiles, serialized as a TOML array of tables (`[[profile]]`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ProfileStore {
    #[serde(default, rename = "profile")]
    pub profiles: Vec<Profile>,
}

impl ProfileStore {
    /// Parse a store from TOML text.
    pub fn from_toml(s: &str) -> anyhow::Result<Self> {
        Ok(toml::from_str(s)?)
    }

    /// Serialize the store to pretty TOML text.
    pub fn to_toml(&self) -> anyhow::Result<String> {
        Ok(toml::to_string_pretty(self)?)
    }

    /// Find a profile by exact name.
    pub fn get(&self, name: &str) -> Option<&Profile> {
        self.profiles.iter().find(|p| p.name == name)
    }

    /// Insert `p`, replacing any existing profile with the same name.
    pub fn upsert(&mut self, p: Profile) {
        match self.profiles.iter_mut().find(|e| e.name == p.name) {
            Some(slot) => *slot = p,
            None => self.profiles.push(p),
        }
    }

    /// Remove a profile by name; returns true if one was removed.
    pub fn remove(&mut self, name: &str) -> bool {
        let before = self.profiles.len();
        self.profiles.retain(|p| p.name != name);
        self.profiles.len() != before
    }

    /// Profile names, in stored order.
    pub fn names(&self) -> Vec<&str> {
        self.profiles.iter().map(|p| p.name.as_str()).collect()
    }

    /// Load the store from `path`; a missing file yields an empty store (not an error).
    pub fn load(path: &std::path::Path) -> anyhow::Result<Self> {
        match std::fs::read_to_string(path) {
            Ok(s) => Self::from_toml(&s),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(e.into()),
        }
    }

    /// Write the store to `path`, creating parent directories as needed.
    pub fn save(&self, path: &std::path::Path) -> anyhow::Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(path, self.to_toml()?)?;
        Ok(())
    }

    /// Load from the default path; if it has no profiles, return a store seeded with the
    /// built-in defaults (not written to disk until [`save`](Self::save) is called).
    pub fn load_or_seed(path: &std::path::Path) -> anyhow::Result<Self> {
        let store = Self::load(path)?;
        if store.profiles.is_empty() {
            Ok(Self::seeded())
        } else {
            Ok(store)
        }
    }

    /// Built-in starter profiles.
    pub fn seeded() -> Self {
        ProfileStore {
            profiles: vec![wyze_pan_v2()],
        }
    }
}

/// Default profiles file: `$XDG_CONFIG_HOME/tempest-rs/profiles.toml`, falling back to
/// `$HOME/.config/tempest-rs/profiles.toml`, then the current directory.
pub fn default_path() -> PathBuf {
    if let Some(x) = std::env::var_os("XDG_CONFIG_HOME") {
        if !x.is_empty() {
            return PathBuf::from(x).join("tempest-rs/profiles.toml");
        }
    }
    if let Some(h) = std::env::var_os("HOME") {
        if !h.is_empty() {
            return PathBuf::from(h).join(".config/tempest-rs/profiles.toml");
        }
    }
    PathBuf::from("tempest-rs-profiles.toml")
}

/// Seeded profile for the project's reference target (the user's Wyze Cam Pan v2 rig).
fn wyze_pan_v2() -> Profile {
    Profile {
        name: "Wyze Cam Pan v2 @ 893 MHz".into(),
        note: Some(
            "RSPdx, log-periodic + bias-tee preamp on Antenna B. Capture at 893 MHz keeps \
             the ~889 MHz interferer at the band edge; peak comb ~891 MHz."
                .into(),
        ),
        device: Some("driver=sdrplay".into()),
        center_freq: Some(893.0e6),
        sample_rate: Some(10.0e6),
        gain: None, // AGC; IFGR 28 / RFGR 4 is cleaner when set manually
        antenna: Some("Antenna B".into()),
        bandwidth: Some(8.0e6),
        bias_tee: true,
        line_rate: Some(33752.1),
        height: Some(1687),
        width: None,
        persistence: Some(0.75),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seed_roundtrips_through_toml() {
        let store = ProfileStore::seeded();
        let toml = store.to_toml().unwrap();
        let back = ProfileStore::from_toml(&toml).unwrap();
        assert_eq!(store, back);
        // The seeded profile is addressable and carries its timing.
        let w = back.get("Wyze Cam Pan v2 @ 893 MHz").unwrap();
        assert_eq!(w.height, Some(1687));
        assert_eq!(w.antenna.as_deref(), Some("Antenna B"));
        assert!(w.bias_tee);
    }

    #[test]
    fn upsert_replaces_and_remove_works() {
        let mut store = ProfileStore::default();
        store.upsert(Profile::named("a"));
        let mut a2 = Profile::named("a");
        a2.center_freq = Some(100.0e6);
        store.upsert(a2);
        assert_eq!(store.profiles.len(), 1);
        assert_eq!(store.get("a").unwrap().center_freq, Some(100.0e6));
        assert!(store.remove("a"));
        assert!(!store.remove("a"));
        assert!(store.profiles.is_empty());
    }

    #[test]
    fn missing_file_is_empty_store() {
        let p = std::path::Path::new("/nonexistent/tempest-rs/does-not-exist.toml");
        let store = ProfileStore::load(p).unwrap();
        assert!(store.profiles.is_empty());
    }

    #[test]
    fn empty_fields_are_omitted_from_toml() {
        let mut store = ProfileStore::default();
        store.upsert(Profile::named("bare"));
        let toml = store.to_toml().unwrap();
        assert!(toml.contains("name = \"bare\""));
        // Optionals left unset should not appear.
        assert!(!toml.contains("center_freq"));
        assert!(!toml.contains("bias_tee"));
    }
}
