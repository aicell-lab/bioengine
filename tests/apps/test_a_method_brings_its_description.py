"""An agent asks ``service.infer.__doc__`` first. It was empty for every method of an app."""

from hypha_rpc.utils import callable_doc

from tests.apps._proxy_double import ProxyDouble


def _method(description):
    proxy = object.__new__(ProxyDouble)
    return proxy._create_deployment_function(
        {
            "name": "infer",
            "description": description,
            "parameters": {"type": "object", "properties": {}},
        }
    )


def test_the_description_is_what_the_client_gets() -> None:
    method = _method("Run a model.\n\nReturns a request id.\n")
    assert callable_doc(method) == (
        "Run a model.\n\nReturns a request id.\n\n"
        "Parameters, types and defaults: see .__schema__"
    )
    assert method.__schema__["description"] == "Run a model.\n\nReturns a request id.\n"


def test_without_a_description_it_still_says_where_to_look() -> None:
    for nothing in ("", None):
        assert callable_doc(_method(nothing)).startswith("Parameters, types")
