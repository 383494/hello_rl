{
  description = "Python RL project with PyTorch and Gymnasium";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-25.05";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = nixpkgs.legacyPackages.${system};
        python = pkgs.python312;
      in
      {
        devShells.default = pkgs.mkShell {
          packages = [
            (python.withPackages (p: [
              p.pip
              p.gymnasium
              p.torch
              p.pygame
            ]))
          ];
        };
      }
    );
}

