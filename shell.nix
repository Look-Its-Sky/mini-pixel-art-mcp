{ cuda ? false }:

let
  nixpkgs = builtins.fetchTarball {
    url = "https://codeload.github.com/NixOS/nixpkgs/tar.gz/2786a2a72088ecf32aea5b3ec52099e6a7cff78f";
    sha256 = "0fm3lxj743j3ksdhs31lb2sn9bkix3kvam2qb4hc8ipr2yzmbxbz";
  };
  pkgs = import nixpkgs {
    system = "x86_64-linux";
    config = {
      allowUnfree = cuda;
      cudaCapabilities = [ "8.6" ];
    };
  };
  runtime = pkgs.onnxruntime.override {
    pythonSupport = false;
    openvinoSupport = false;
    cudaSupport = cuda;
    cudaPackages = pkgs.cudaPackages_12_8;
    ncclSupport = false;
    tensorrtSupport = false;
  };
in
pkgs.mkShell {
  packages = [ pkgs.cargo pkgs.rustc pkgs.rustfmt pkgs.clippy pkgs.curl runtime ];
  PIXELFORGE_ORT_LIBRARY = "${runtime}/lib/libonnxruntime.so";
  shellHook = pkgs.lib.optionalString cuda ''
    export LD_LIBRARY_PATH="/run/opengl-driver/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  '';
}
