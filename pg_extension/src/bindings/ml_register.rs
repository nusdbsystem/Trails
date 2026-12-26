use once_cell::sync::Lazy;
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyList};
use serde_json::json;
use std::path::Path;

/*
 The Python side of the extension: model_selection/pg_interface.py. It is read from the code of the system
 (the folder model_selection, which is on the Python path) when a database session first calls it, so a change
 to it needs no new build of the extension. The interpreter lives as long as the database session, so whatever
 a Python function keeps in the module is still there at the next call.
 */
pub static PY_MODULE: Lazy<Py<PyModule>> = Lazy::new(|| {
    Python::with_gil(|py| -> Py<PyModule> {
        let sys_path: &PyList = py.import("sys").unwrap().getattr("path").unwrap().downcast().unwrap();
        let source = sys_path
            .iter()
            .map(|folder| Path::new(&folder.to_string()).join("pg_interface.py"))
            .find(|path| path.is_file())
            .map(|path| std::fs::read_to_string(path).unwrap())
            .unwrap_or_else(|| panic!("pg_interface.py not found on the Python path: is the code of TRAILS there?"));
        PyModule::from_code(py, &source, "", "").unwrap().into()
    })
});

/*
 Calls function_name(parameters) of a Python module, or function_name(parameters, payload) when there is a
 payload, which arrives in Python as a bytearray. Parameters and answer are JSON strings.
 A Python exception is answered as {"Errored": ...}.
 */
pub fn call_python(
    py_module: &Lazy<Py<PyModule>>,
    function_name: &str,
    parameters: &str,
    payload: Option<&[u8]>,
) -> String {
    Python::with_gil(|py| -> String {
        let function = py_module.getattr(py, function_name).unwrap();
        let result = match payload {
            Some(bytes) => function.call1(py, (parameters, PyByteArray::new(py, bytes))),
            None => function.call1(py, (parameters,)),
        };
        match result {
            Ok(answer) => answer.extract(py).unwrap(),
            Err(e) => {
                let traceback = e.traceback(py).and_then(|t| t.format().ok()).unwrap_or_default();
                json!({ "Errored": format!("{traceback} {e}") }).to_string()
            }
        }
    })
}
