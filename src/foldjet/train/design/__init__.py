"""The shared training loop of the design trainers.

AlphaProtein Novo and ProteinMPNN / LigandMPNN own their loop; PXDesign, BoltzGen
and RFD4 run upstream's (Lightning / Protenix) with the engine's step plugged in.
What they share lives here once:

* ``config``: ``--set KEY=VALUE`` onto a config dataclass;
* ``graphs``: one captured CUDA graph per key (side-stream warm-up, one pool), the ambient autocast;
* ``loop``: the ``Trainer`` base (resume, loader, precapture, steady-window meter,
  log rows, periodic hook, checkpoints) and the backend line;
* ``checkpoint``: ``last.pt`` write / load / resume;
* ``optim``: the parameter average (``Ema``) and the optimizer step as one CUDA graph;
* ``runtime``: the run-wide deterministic mode, entered once by ``design train``;
* ``logs``: the log row format, ``log.jsonl``, the summary writer;
* ``cli``: the one ``design train --model X`` dispatch.
"""
