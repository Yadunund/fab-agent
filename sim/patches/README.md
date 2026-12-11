# Patches to external tools

Applied to local clones in `external/` before building.

- `bambu-rs-ftp-binary-mode.patch`: the FTPS client requests binary mode after login. FTP
  defaults to ASCII mode, in which a compliant server rewrites CR-LF pairs inside a binary
  `.gcode.3mf` and corrupts the zip.
