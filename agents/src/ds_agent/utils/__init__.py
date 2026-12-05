"""DS Agent — utilities package.

Import submodules directly; this initializer deliberately re-exports nothing:

- ``ds_agent.utils.aws`` — logger factory, boto3 session/client config, region, session id, timestamp
- ``ds_agent.utils.progress`` — ProgressCallback, ChatProgressCallback, SilentProgressCallback
- ``ds_agent.utils.status_renderer`` — render_status
- ``ds_agent.utils.terminal`` — Color, banner, help_text, bold, green, yellow, red, cyan, blue, dim

Eager re-exports here would make ``import ds_agent.utils.aws`` pull in
``status_renderer``, which imports ``ds_agent.context``, which imports
``ds_agent.utils.aws`` — a circular import that fails whenever ``ds_agent.context``
is the entry point.
"""
