{
  description = "Shard distributed inference runtime";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-26.05";

    # Keep llama.cpp independent from nixpkgs so upgrades remain deliberate.
    llama-cpp = {
      url = "github:ggml-org/llama.cpp/b9190";
      flake = false;
    };
  };

  outputs = { nixpkgs, llama-cpp, ... }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; };
      shard = pkgs.stdenv.mkDerivation {
        pname = "shard";
        version = "0.6.0";
        src = pkgs.lib.fileset.toSource {
          root = ./.;
          fileset = pkgs.lib.fileset.unions [
            ./CMakeLists.txt
            ./LICENSE
            ./README.md
            ./common
            ./coordinator
            ./docs
            ./patches
            ./scripts
            ./tests
            ./worker
          ];
        };

        nativeBuildInputs = with pkgs; [
          cmake
          ninja
          pkg-config
          patch
          openssl
          makeWrapper
        ];
        buildInputs = with pkgs; [ openssl ];

        cmakeFlags = [
          "-DCMAKE_BUILD_TYPE=Release"
          "-DLLAMA_CPP_SOURCE=${llama-cpp}"
        ];
        doCheck = true;
        checkPhase = ''
          ctest --output-on-failure
        '';
        postInstall = ''
          wrapProgram $out/bin/shard-generate-dev-certs \
            --prefix PATH : ${pkgs.lib.makeBinPath [ pkgs.openssl ]}
        '';

        meta = with pkgs.lib; {
          description = "Authenticated coordinator and workers for distributed GGUF inference";
          homepage = "https://github.com/Abdirix/shard";
          license = licenses.mit;
          platforms = [ "x86_64-linux" ];
        };
      };
    in
    {
      packages.${system} = {
        default = shard;
        inherit shard;
      };

      apps.${system} = {
        default = {
          type = "app";
          program = "${shard}/bin/shard-coordinator";
          meta.description = "Run the Shard coordinator";
        };
        coordinator = {
          type = "app";
          program = "${shard}/bin/shard-coordinator";
          meta.description = "Run the Shard coordinator";
        };
        worker = {
          type = "app";
          program = "${shard}/bin/shard-worker";
          meta.description = "Run a Shard inference worker";
        };
        generate-certs = {
          type = "app";
          program = "${shard}/bin/shard-generate-dev-certs";
          meta.description = "Generate local Shard development certificates";
        };
      };

      checks.${system}.default = shard;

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
