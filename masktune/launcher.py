from masktune.compat import patch_gradio_schema_parsing
from masktune.pipeline import configure_runtime
from masktune.ui import build_demo



def create_app():
    patch_gradio_schema_parsing()
    configure_runtime()
    return build_demo()



def launch_app() -> None:
    demo = create_app()
    app = demo.queue(max_size=8, default_concurrency_limit=1)

    try:
        # show_api=False avoids a Gradio schema edge case in some pinned dependency combos.
        app.launch(show_api=False)
    except ValueError as exc:
        if "localhost is not accessible" not in str(exc):
            raise

        # Retry with a public share link when local loopback checks fail in proxied environments.
        app.launch(show_api=False, share=True)
