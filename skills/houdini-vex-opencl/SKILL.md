---
name: houdini-vex-opencl
description: Author, patch, compile-check, and optimize VEX wrangles, OpenCL GPU SOP kernels, Python SOPs, and APEX scripts in HoudiniLens v2.0.
---

# VEX & OpenCL GPU Kernel Workflow

1. **Check idioms first:** Query `search_houdini_docs(query=..., domain='vex'|'opencl'|'apex')`.
2. **Choose the right runtime:**
   - **VEX (`attribwrangle` / `volumewrangle`):** Fast CPU SIMD for point/prim/volume math and attribute manipulation.
   - **OpenCL (`opencl`):** GPU-accelerated parallel execution when `get_hardware_profile` reports OpenCL support on large (>250k element) meshes/fields.
   - **Python SOP (`python`):** Pipeline/file I/O only — never hot per-point loops.
3. **Author with diagnostics:** Use `author_node_code(..., auto_create_ch_parms=True, verify=True)` to automatically generate spare parameters from `chf/chi/chv/chs/chramp`, parse line/column compiler diagnostics, and inspect `attribute_diff`.
4. **Iterate minimally:** Patch failing lines with `search_replace` blocks rather than rewriting whole kernels.
5. **Verify numerical safety:** Always follow with `validate_node(..., expectations={'no_errors': True, 'no_invalid_numbers': True})` with a `max_elements` covering the full mesh (bulk float buffer scanning runs in milliseconds).
