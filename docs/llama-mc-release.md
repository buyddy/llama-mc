# Package and install llama-mc

Build all three CUDA plugins following the [root build guide](../BUILD_AGENT.md). From the repository root, package the engine into one ZIP.

~~~sh
sh tools/release/package.sh release/engine v1.1.1
~~~

llama-mc v1.1.1 is built from the `codex/llama-mc` branch. To publish it, attach the ZIP and its `.sha256` to a GitHub Release for the matching source revision. The package and checksum are written to the project's `release/` directory. Git ignores the entire directory, including the assembled engine in `release/engine`. If needed, set `RELEASE_OUT` to an absolute output path.

## Install from a release

Extract the release ZIP and run `sh install.sh` from the extracted directory. The installer writes to `~/.local/llama-mc` and links `~/.local/bin/llama-server-mc`. Use `sudo sh install.sh` to install to `/usr/local/llama-mc` and link `/usr/local/bin/llama-server-mc`.

After publication, the installer can also fetch and verify the ZIP. Substitute the GitHub owner and repository. For a custom GitHub tag, set `RELEASE_TAG`.

~~~sh
curl -fsSL https://raw.githubusercontent.com/OWNER/REPOSITORY/llama-mc-v1.1.1/tools/release/install.sh |
  REPOSITORY=OWNER/REPOSITORY VERSION=v1.1.1 sh
~~~

See the [project README](../README.md) for selecting devices and configuring ToshLLM.

## Uninstall

Use `sh "$HOME/.local/llama-mc/uninstall.sh"` for a per-user install, or `sudo sh /usr/local/llama-mc/uninstall.sh` for a system-wide install. If you used `IMC_INSTALL_DIR` to choose a custom absolute path, set it again when uninstalling.
