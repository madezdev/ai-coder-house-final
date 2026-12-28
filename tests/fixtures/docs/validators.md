# Validators

A validator is a function that checks or transforms a value while a model is built. Each validator runs for one field, and the validator decorators below attach it to the model class.

## Field validator

Use `field_validator` to validate one field. A validator can run in `mode='after'`, `mode='before'`, `mode='plain'` or `mode='wrap'`. The validator receives the value and returns the value that the model keeps.

```python
from pydantic import BaseModel, field_validator

class User(BaseModel):
    name: str

    @field_validator('name')
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError('name is blank')
        return value
```

## Before and after

A validator with mode='before' sees the raw input, so the value can still be of any type. A validator with mode='after' runs once the standard validation passed, so the value already has the declared type. Prefer the after validator: it is easier to write and type checkers understand it. Use the before validator to clean the input, for example to split a comma separated string into a list.

```python
@field_validator('tags', mode='before')
@classmethod
def split_tags(cls, value):
    if isinstance(value, str):
        return value.split(',')
    return value
```

## Model validator

A `model_validator` checks the whole model, for example that two fields agree. In mode='after' the validator is an instance method and gets the finished model. In mode='before' the validator is a class method and gets the raw input data.

## Errors in a validator

Raise `ValueError` or `AssertionError` inside a validator to report a failure. The validator error is collected with the others and shown in a `ValidationError` that lists the location of every problem.

## Validating several fields

Pass several names to `field_validator` to run the same validator on each of them, or `'*'` to run it on every field. The validator receives an `info` argument when it needs the name of the field being checked or the values of the fields validated before it. Fields are validated in the order they are declared, so a validator can only rely on the fields declared above it.

```python
@field_validator('first', 'last')
@classmethod
def capitalize(cls, value: str) -> str:
    return value.title()
```

## Reusing a validator

A validator written as a plain function can be reused with `AfterValidator` and `BeforeValidator` inside `Annotated`. The validator then travels with the type, so every field that uses the annotated type gets the same check without repeating the decorator. This is the way to share a validator between models, for example a check that a string is a valid postal code.

```python
from typing import Annotated
from pydantic import AfterValidator

def check_code(value: str) -> str:
    if len(value) != 4:
        raise ValueError('a postal code has four characters')
    return value

PostalCode = Annotated[str, AfterValidator(check_code)]
```

## Validators and defaults

Default values are not validated unless the field sets `validate_default=True`. A validator that must also see the default needs that option, otherwise the validator only runs for values that the caller passes in. The wrap validator receives the next handler and can decide whether to call it, which makes it the right tool to catch an error and return a fallback value.
