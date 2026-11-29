use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }

    for name in ["NVCC", "CUDA_HOME", "CUDA_PATH", "SKANI_CUDA_ARCH", "PATH"] {
        println!("cargo:rerun-if-env-changed={name}");
    }
    println!("cargo:rerun-if-changed=src/cuda.cu");
    println!("cargo:rerun-if-changed=src/cuda_fused.cuh");

    let cuda_home = env::var_os("CUDA_HOME")
        .or_else(|| env::var_os("CUDA_PATH"))
        .map(PathBuf::from);
    let nvcc = env::var_os("NVCC")
        .map(PathBuf::from)
        .or_else(|| cuda_home.as_ref().map(|home| home.join("bin/nvcc")))
        .unwrap_or_else(|| PathBuf::from("nvcc"));
    let arch = env::var("SKANI_CUDA_ARCH").unwrap_or_else(|_| "compute_75".into());
    let virtual_arch = arch
        .strip_prefix("sm_")
        .map_or_else(|| arch.clone(), |arch| format!("compute_{arch}"));
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let status = Command::new(&nvcc)
        .args([
            "--lib",
            "--std=c++17",
            "-O3",
            "-Xcompiler=-fPIC",
            "--default-stream=per-thread",
        ])
        .arg(format!("-gencode=arch={virtual_arch},code={arch}"))
        .arg("-o")
        .arg(out_dir.join("libskani_cuda.a"))
        .arg("src/cuda.cu")
        .status()
        .unwrap_or_else(|err| {
            panic!("could not run {} for the cuda feature: {err}", nvcc.display())
        });
    assert!(status.success(), "nvcc failed with {status}");

    let nvcc_path = if nvcc.components().count() > 1 {
        nvcc.canonicalize().ok()
    } else {
        env::var_os("PATH").and_then(|path| {
            env::split_paths(&path).find_map(|dir| dir.join(&nvcc).canonicalize().ok())
        })
    };
    let inferred_home = nvcc_path.as_deref().and_then(Path::parent).and_then(Path::parent);
    if let Some(home) = cuda_home.as_deref().or(inferred_home) {
        let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
        for directory in ["lib64".into(), format!("targets/{arch}-linux/lib"), "lib".into()] {
            let directory = home.join(directory);
            if directory.is_dir() {
                println!("cargo:rustc-link-search=native={}", directory.display());
            }
        }
    }
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=skani_cuda");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
