import gradio.blocks as gr_blocks
import gradio_client.utils as gr_client_utils


_PATCHED = False


def patch_gradio_schema_parsing() -> None:
    """Handle boolean JSON schema nodes in some gradio dependency combinations."""
    global _PATCHED
    if _PATCHED:
        return

    orig_get_type = gr_client_utils.get_type
    orig_json_schema_to_type = gr_client_utils._json_schema_to_python_type

    def safe_gr_client_get_type(schema):
        if isinstance(schema, bool):
            return "Any"
        return orig_get_type(schema)

    def safe_gr_client_json_schema_to_type(schema, defs):
        if isinstance(schema, bool):
            return "Any"
        return orig_json_schema_to_type(schema, defs)

    gr_client_utils.get_type = safe_gr_client_get_type
    gr_client_utils._json_schema_to_python_type = safe_gr_client_json_schema_to_type
    gr_blocks.client_utils.get_type = safe_gr_client_get_type
    gr_blocks.client_utils._json_schema_to_python_type = safe_gr_client_json_schema_to_type

    _PATCHED = True
