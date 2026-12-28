# Strict mode

By default Pydantic runs in lax mode: it converts compatible values, so the text '123' becomes the integer 123. Strict mode turns those conversions off and rejects a value of the wrong type.

## Strict in a field

Use `Field(strict=True)` or the `StrictInt`, `StrictStr` and `StrictBool` types to make one field strict. A strict integer field rejects the text '123' with a validation error.

```python
from pydantic import BaseModel, Field

class Item(BaseModel):
    count: int = Field(strict=True)

Item(count='123')  # ValidationError
```

## Strict in a model

Set `strict=True` in the model configuration to make every field strict. A single call can also ask for strict validation with the `strict` argument of `model_validate`, without changing the model.

## Strict and JSON

The rules of strict mode differ a little for JSON input: a JSON string can still be read as a date or an enum member, because JSON has no such types of its own.

## What counts as strict

In strict mode a boolean is not accepted for an integer field, a float with a fractional part is not accepted for an integer field, and a tuple is not accepted for a list field. The text 'true' is not accepted for a boolean. Each type documents the inputs that its strict version accepts, and the conversion table of Pydantic marks which conversions work in lax mode only.

## Strict types

The strict types can be used inside containers: `list[StrictInt]` checks that every item is a real integer. They are handy when only some fields of a model need strict validation and the rest of the fields should keep converting values as usual.

```python
from pydantic import BaseModel, StrictInt

class Batch(BaseModel):
    sizes: list[StrictInt]
```

## Strict and the dataclasses

The standard library dataclasses and the Pydantic dataclasses accept the same `strict` option as the models. A dataclass that is strict rejects instances of a different class, even when their fields would be valid, so strict mode is a good fit for code that exchanges data with trusted internal callers.

## When to use strict mode

Use strict mode at the boundary of a system when a wrong type is a bug of the caller, for example in an internal service. Keep lax mode for input that humans type or that comes from forms and query strings, where the text '10' is a common way to write the number 10.
