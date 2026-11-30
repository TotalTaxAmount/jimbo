{
  pkgs ? import <nixpkgs> {
    overlays = [
      (import (
        fetchTarball "https://codeload.github.com/oxalica/rust-overlay/tar.gz/a286e5b998e852297a403786f063fb2c9fe7f57a"
      ))
    ];
    config.allowUnfree = true;
  },
}:

let
  rustToolchain = pkgs.rust-bin.stable.latest.default;
  python = pkgs.python3.withPackages (ps: [
    (ps.torch.override {
      # cudaSupport = true;
    })
    ps.numpy
    ps.pytest
  ]);
in
pkgs.mkShell {
  buildInputs = [
    rustToolchain
    pkgs.rust-analyzer
    python
  ];

  RUST_LOG = "debug";
}
