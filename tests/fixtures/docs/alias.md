# Alias

An alias gives a field another name in the input or in the output. It is useful when the data comes from a system whose names are not valid Python identifiers or do not follow your conventions.

## Field alias

Set `alias` in `Field` to read the field from a different key. The model is filled with the alias, and the attribute keeps its Python name.

```python
from pydantic import BaseModel, Field

class Customer(BaseModel):
    full_name: str = Field(alias='fullName')

Customer(fullName='Ana Pereyra')
```

## Validation and serialization

`validation_alias` only changes the key read when the model is validated, and `serialization_alias` only changes the key written when the model is dumped with `by_alias=True`. Use both when the input and the output names differ.

## AliasChoices

`AliasChoices` lists several keys that may carry the same value. The first key found in the input wins. `AliasPath` reaches into a nested structure with a path of keys and indexes.

```python
from pydantic import AliasChoices, BaseModel, Field

class Order(BaseModel):
    code: str = Field(validation_alias=AliasChoices('code', 'order_code'))
```

## Populate by name

By default a model accepts only the alias. Set `populate_by_name=True` in the model configuration to accept the alias and also the attribute name, which keeps the code readable in tests.

## Alias generators

A model can derive every alias from the attribute name with `alias_generator` in its configuration. The generator receives the name of the field and returns the alias, so a camelCase API can be served from snake_case attributes without writing an alias for each field. Pydantic ships `to_camel`, `to_pascal` and `to_snake` as ready made generators.

```python
from pydantic import BaseModel, ConfigDict
from pydantic.alias_generators import to_camel

class Address(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel)

    street_name: str
    postal_code: str
```

## Aliases and serialization

When a model is dumped, the attribute names are used unless `by_alias=True` is passed. FastAPI, for instance, dumps response models by alias by default. A field that has a `validation_alias` but no `serialization_alias` is written with the attribute name, so the round trip of a model through its own output needs the same alias on both sides.

## Priority of the alias settings

An alias set in `Field` wins over the alias generator of the model, and `validation_alias` and `serialization_alias` win over `alias` for their own direction. The alias priority can be changed per field with `alias_priority`, which decides whether the generator may replace an alias that was set by hand.
