# TypeAdapter

A `TypeAdapter` validates and serializes any type without defining a BaseModel class. It is the tool to check a list of integers, a dictionary or a TypedDict that comes from outside.

## Validate a list

Build the adapter once with the type and reuse it. The adapter keeps the validation machinery, so creating it in a loop wastes time.

```python
from pydantic import TypeAdapter

adapter = TypeAdapter(list[int])
adapter.validate_python(['1', 2, 3])
```

## Parse JSON

`validate_json` parses and validates JSON text in one step, and `dump_json` writes the value back. Both are faster than going through the `json` module first.

## JSON schema

`json_schema()` returns the JSON schema of the type, which is handy to document the shape of data that is not a model.

## Dumping values

`dump_python` turns a value into plain Python objects, and `dump_json` returns JSON bytes. Both accept the options `exclude_none`, `by_alias` and `mode`, so the adapter is a complete replacement for a model when only the serialization of a type is needed. The adapter can also dump a list of models in one call.

```python
from pydantic import BaseModel, TypeAdapter

class Point(BaseModel):
    x: int
    y: int

points = TypeAdapter(list[Point])
points.dump_json(points.validate_python([{'x': 1, 'y': 2}]))
```

## Adapters for unions

An adapter is the simplest way to validate a union at the top level of a document. `TypeAdapter(Cat | Dog)` validates a value against either model, and with `Annotated` and a discriminator it validates a list of tagged objects without a wrapper model. The same technique validates the answer of a tool that returns one of several shapes.

## Strict and context

`validate_python` and `validate_json` accept the arguments `strict` and `context`. The context is a dictionary that the validators can read, which is how a validator learns about a request or a database connection without global state.

## Performance

Creating an adapter builds the validator of the type, which is the expensive part. Create it at module level, or cache it, and call the validate methods many times. Building an adapter inside a request handler repeats that work on every request.
