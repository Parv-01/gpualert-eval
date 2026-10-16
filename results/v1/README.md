# v1 results kept for the record

These are the Experiment 2 outputs behind arXiv:2607.01409v1, kept unchanged.

In v1 the baseline named `redirect` was `subprocess.run(cmd, stdout=f)`: a
direct Python launch with no shell. On `exec_failure` that leaves an empty
file because Python raises `FileNotFoundError` before the child exists. Real
shell redirection (`sh -c 'cmd > log 2>&1'`) writes a "not found" line, as
`nohup` did in the same v1 run. From v2 on the experiment reports four
methods: `gpualert`, `shell_redirect`, `nohup` and `popen_direct` (the old
`redirect`). Thanks to the external reader who reported this with a script.
