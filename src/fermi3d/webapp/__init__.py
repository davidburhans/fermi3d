"""Webapp for turning uploaded photos into 3D models.

Layering (dependencies point inward):

- :mod:`fermi3d.webapp.jobs`       domain: Job records + the legal transition table
- :mod:`fermi3d.webapp.journal`    append-only fsynced event log (recovery source)
- :mod:`fermi3d.webapp.store`      job store: journal-first writes, corrupt-proof projection
- :mod:`fermi3d.webapp.gpu`        free-VRAM probe port + nvidia-smi adapter
- :mod:`fermi3d.webapp.multiview`  synthesize the posed dataset inference_mv.py requires
- :mod:`fermi3d.webapp.runner`     Pixal3D subprocess adapter
- :mod:`fermi3d.webapp.service`    orchestration: submit gate, serial worker loop
- :mod:`fermi3d.webapp.http_api`   pure request dispatch (testable without sockets)
"""
