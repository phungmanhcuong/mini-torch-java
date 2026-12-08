# Security

## Weight files

`Safetensors.load` reads files from others. It is written to refuse a wrong file rather than trust it: the header
length, every tensor's place and size, the text encoding and the nesting depth are checked before any number is
read, and reading a file can never run code. If you find a file that makes it crash, hang or read outside the
file, that is a security bug.

## Reporting a vulnerability

Please do not put exploit details in a public issue. Open an issue titled "Security contact" with no details, and
the maintainer will reply with a private channel. Then send the version or commit, what you observed, and how to
reproduce it.
