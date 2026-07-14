{
  pkgs ? import <nixpkgs> {
    overlays = [
      (import (
        fetchTarball "https://codeload.github.com/oxalica/rust-overlay/tar.gz/a286e5b998e852297a403786f063fb2c9fe7f57a"
      ))
    ];
  },
}:

let
  rustToolchain = pkgs.rust-bin.stable.latest.default;
in
pkgs.mkShell {
  buildInputs = [
    rustToolchain
    pkgs.rust-analyzer
  ];

  RUST_LOG = "debug";
}
