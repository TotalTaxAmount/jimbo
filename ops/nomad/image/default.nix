{
  pkgs ? import <nixpkgs> { },
  bundle ? ./bundle,
  tag ? "t5.3",
}:

let
  bundlePath =
    if builtins.isPath bundle then
      bundle
    else
      builtins.path {
        path = /. + bundle;
        name = "jimbo-bench-bundle";
      };

  runtimeEnv = pkgs.buildEnv {
    name = "jimbo-bench-runtime";
    paths = with pkgs; [
      bash
      coreutils
      gnugrep
      findutils
    ];
  };

  image = pkgs.dockerTools.buildLayeredImage {
    name = "jimbo-bench";
    inherit tag;
    contents = [ runtimeEnv ];
    extraCommands = ''
      mkdir -p opt/jimbo
      cp -r ${bundlePath}/. opt/jimbo/
      cp ${./run-bench.sh} opt/jimbo/run-bench.sh
      chmod 755 opt/jimbo/run-bench.sh opt/jimbo/bin/bench opt/jimbo/lib/ld-linux-x86-64.so.2
    '';
    config = {
      Cmd = [ "/opt/jimbo/run-bench.sh" ];
      WorkingDir = "/data";
      User = "2000:2000";
    };
  };
in
{
  inherit image;
  bundle = bundlePath;
}
