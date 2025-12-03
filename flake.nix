{
  description = "Shard C++ and llama.cpp development environment";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-26.05";

    # Keep llama.cpp independent from the nixpkgs package revision so Shard
    # can upgrade it deliberately and review those changes in its own lock.
    llama-cpp = {
      url = "github:ggml-org/llama.cpp/b9190";
      flake = false;
    };
  };

  outputs = { nixpkgs, llama-cpp, ... }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; };
    in
    {
      devShells.${system}.default = pkgs.mkShell {
        packages = with pkgs; [
          cmake
          clang-tools
          ninja
          pkg-config
          gcc
          gdb
          openssl
        ];

        LLAMA_CPP_SOURCE = llama-cpp;

        shellHook = ''
          echo "Shard development shell"
          echo "llama.cpp source: $LLAMA_CPP_SOURCE"
        '';
      };
    };
}
