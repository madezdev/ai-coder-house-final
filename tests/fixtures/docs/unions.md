# Unions

A union lets a field hold values of several types. A union of types is written `int | str`. Every union is checked at run time, and the way the union picks its member matters.

## Smart mode

By default a union validates in smart mode: the union tries every member and keeps the best match, so an exact type wins over a conversion. The union returns the first member that accepts the value without converting it, and falls back to the member that converts it.

## Left to right mode

With `union_mode='left_to_right'` the union returns the first member that validates. The order of the members of the union is then part of the contract.

## Discriminated unions

A discriminated union uses one field, the discriminator, to pick the member of the union directly. The union does not try every member, so validation is faster and the error of a bad value points to one member only. Declare the discriminator with `Field(discriminator='kind')`, and give each member a `Literal` for that field.

```python
from typing import Literal
from pydantic import BaseModel, Field

class Cat(BaseModel):
    kind: Literal['cat']

class Dog(BaseModel):
    kind: Literal['dog']

class Pet(BaseModel):
    animal: Cat | Dog = Field(discriminator='kind')
```

## Errors in a union

When no member of a union accepts the value, the error lists every member that failed. A discriminated union reports only the member selected by the discriminator.

## Unions of models

A union of models checks the input against each model. In smart mode the model with the most fields set wins when several members accept the same dictionary, which means that two similar models can be confused. Add a discriminator as soon as the members of a union look alike, because it removes the guess.

## Nested discriminators

A union can be nested: the outer union picks a member with one discriminator, and that member holds another union with its own discriminator. Use `Annotated[Cat | Dog, Field(discriminator='kind')]` to attach the discriminator to a type alias, and reuse the alias in every model that needs the same union.

```python
from typing import Annotated

Pet = Annotated[Cat | Dog, Field(discriminator='kind')]

class Owner(BaseModel):
    pets: list[Pet]
```

## Callable discriminators

When the input has no single field that tells the members apart, a `Discriminator` built with a function can compute the tag from the raw value. The function receives the input, a dictionary or an instance, and returns the tag of the member. Mark each member with `Tag` so the union knows which function result matches which member.

## Optional and union

An optional field is a union with `None`. `int | None` accepts an integer or `None`, and the field is still required unless it has a default value.
