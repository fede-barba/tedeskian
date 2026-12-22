use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::Duration;
use tauri::{Manager, RunEvent};

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

struct SpeechBackend(Mutex<Option<Child>>);

fn is_backend_running() -> bool {
    let addr = SocketAddr::from(([127, 0, 0, 1], 8765));
    TcpStream::connect_timeout(&addr, Duration::from_millis(200)).is_ok()
}

fn resolve_sidecar_path() -> Option<PathBuf> {
    let exe_dir = std::env::current_exe().ok()?.parent()?.to_path_buf();
    let bin_name = if cfg!(target_os = "windows") {
        "tedeskian-speech.exe"
    } else {
        "tedeskian-speech"
    };

    let candidate = exe_dir.join(bin_name);
    if candidate.is_file() {
        return Some(candidate);
    }

    None
}

fn spawn_sidecar(app_handle: &tauri::AppHandle) -> Option<Child> {
    if is_backend_running() {
        return None;
    }

    let sidecar_path = resolve_sidecar_path()?;
    let mut cmd = Command::new(sidecar_path);
    cmd.args(["--host", "127.0.0.1", "--port", "8765", "--watch-stdin"])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null());

    if let Ok(cache_root) = app_handle.path().app_cache_dir() {
        let _ = std::fs::create_dir_all(&cache_root);
        cmd.env("XDG_CACHE_HOME", &cache_root)
            .env("SUPERTONIC_CACHE_DIR", cache_root.join("supertonic3"))
            .env("HF_HOME", cache_root.join("huggingface"))
            .env("CACTUS_TELEMETRY", "0");
    }

    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);

    cmd.spawn().ok()
}

fn stop_sidecar(app_handle: &tauri::AppHandle) {
    if let Some(state) = app_handle.try_state::<SpeechBackend>() {
        if let Ok(mut guard) = state.0.lock() {
            if let Some(mut child) = guard.take() {
                drop(child.stdin.take());
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let app = tauri::Builder::default()
        .setup(|app| {
            let child = spawn_sidecar(app.handle());
            app.manage(SpeechBackend(Mutex::new(child)));
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building tauri application");

    app.run(|app_handle, event| {
        if let RunEvent::Exit = event {
            stop_sidecar(app_handle);
        }
    });
}
