"""The harness that ran the loops of the paper.

* ``core``        -- the loop mechanisms (none, gate, inspector), the result folders and
                     their row schema, and the per-bin curves of a control run.
* ``models``      -- the clients of the model servers (vLLM, Ollama) and of the Claude CLI.
* ``benchmarks``  -- one package per benchmark: the roles, the task lists and the scorer
                     that computes the true quality, which no role sees.
* ``runners``     -- one command-line runner per benchmark, which writes the rows under
                     ``results/loops/<family folder>/<scenario>/``.
* ``tools``       -- data fetch scripts, the sandbox check of the code family, the
                     artifact embeddings and a splitter for large rows files.
"""
