# Working with heterogeneous data

Through this tutorial, we will assume that an entry from our dataset contains heterogeneous data, that can't be stored
in a dataframe, but can be described by a dictionary:

```python
entry = {
    'image': np.array(...),
    'segmentation': np.array(),
    'label': 13,
    'pixel_spacing': [0.3, 0.5],
}
```

and the dataset is basically a list of such dictionaries:

```python
dataset = [{...}, {...}, ...]
```

## The Source

The same data structure can be described with a `Source` dataset:

```python
from connectome import Source


class Images(Source):
    def image(i):
        # get the image given its identifier "i"
        # ...
        # maybe load the data from disk, or a remote server
        # ...
        return ...

    def segmentation(i):
        return ...

    def label(i):
        return ...

    def pixel_spacing(i):
        return ...
```

Here `i` is a unique identifier for each entry from the dataset.

```python
dataset = Images()
i = 'some-identifier'
dataset.image(i)
# np.ndarray(...)
dataset.label(i)
# 42
```

of course the dataset is not a list of dictionaries anymore, but let's
keep in mind this analogy - it will help us to better reason about data
and its transformations.

# Transforming the data

The data often requires pre- and post- processing. Let's write a short snippet, that downsamples the image from the
dictionary above.

```python
entry['image'] = zoom(entry['image'], scale_factor=0.25)
```

Now we have a problem: dictionaries are mutable, which means that we changed the old entry. It would be better to create
a new dictionary instead:

```python
result = entry.copy()
result['image'] = zoom(entry['image'], scale_factor=0.25)
```

This is better, but we still have a problem: data inconsistency. The values `result['image']`
and `result['segmentation']` are of different shape and resolution. Let's fix that:

```python
result = {
    # just zoom
    'image': zoom(entry['image'], scale_factor=0.25),
    # this is a boolean mask, so we need to convert it to float first
    'segmentation': zoom(entry['segmentation'].astype(float), scale_factor=0.25) >= 0.5,
    # the spacial resolution also changed by 0.25
    'pixel_spacing': np.array(entry['pixel_spacing']) / 0.25,
    # only the classification label didn't change
    'label': entry['label'],
}
```

Now `result` is a completely new entry with consistent values for all the keys.

Finally, let's rewrite this as a function, for better reusability:

```python
def zoom(entry):
    return {
        'image': zoom(entry['image'], scale_factor=0.25),
        'segmentation': zoom(entry['segmentation'].astype(float), scale_factor=0.25) >= 0.5,
        'pixel_spacing': np.array(entry['pixel_spacing']) / 0.25,
        'label': entry['label'],
}
```

## Same with connectome

Now we'll rewrite the previous snippet using the `Transform` class from `connectome`:

```python
from connectome import Transform


class Zoom(Transform):
    def image(image):
        return zoom(image, scale_factor=0.25)

    def segmentation(segmentation):
        return zoom(segmentation.astype(float), scale_factor=0.25) >= 0.5

    def pixel_spacing(pixel_spacing):
        return np.array(pixel_spacing) / 0.25

    def label(label):
        return label
```

It looks like we just rewrote each line as a separate function, with 2 notable differences:

1. the name of each _function_ is the output key
2. the _parameter_ names are the input keys

By combining this with the `Source` dataset with can get a new dataset 
with downsampled images:

```python
from connectome import Chain

source = Images()
dataset = Chain(source, Zoom())
```
here `Chain` is a block which allows us to make a composition of 
several transformations. As a shorthand we could also write
```python
dataset = source >> Zoom()
```

and use the resulting `dataset`:

```python
source.image(i).shape
# (512, 512)
dataset.image(i).shape
# (128, 128)
```

## Local parameters

Next, suppose we want a transformation, that makes the pixel spacing
equal `[0.5, 0.5]`. In our dictionary analogy we could do this:

```python
def zoom_to_constant(entry):
    scale_factor = np.array(entry['pixel_spacing']) / 0.5
    
    return {
        'image': zoom(entry['image'], scale_factor=scale_factor),
        'segmentation': zoom(entry['segmentation'].astype(float), scale_factor=scale_factor) >= 0.5,
        'pixel_spacing': np.array(entry['pixel_spacing']) / scale_factor,
        'label': entry['label'],
}
```

Here we introduced a new _local_ variable, which is then reused to calculate 
the transformation.
The same for `Transform` will look like this:

```python
class ZoomToConstant(Transform):
    def _scale_factor(pixel_spacing):
        return np.array(pixel_spacing) / 0.5
    
    def image(image, _scale_factor):
        return zoom(image, scale_factor=_scale_factor)

    def segmentation(segmentation, _scale_factor):
        return zoom(segmentation.astype(float), scale_factor=_scale_factor) >= 0.5

    def pixel_spacing(pixel_spacing, _scale_factor):
        return np.array(pixel_spacing) / _scale_factor

    def label(label):
        return label
```

`_scale_factor` is a _local parameter_, which can only be accessed inside 
other functions by its name. 
Here the same rules apply: the name of the _function_ is the output name, 
the _parameter_ names - are the input keys.

## External parameters

Now let's increase the usability of the transformation and customize the 
value of the resulting pixel_spacing. We'll move 0.5 to function arguments:

```python
def zoom_to_constant(entry, new_spacing):
    scale_factor = np.array(entry['pixel_spacing']) / new_spacing
    
    return {
        'image': zoom(entry['image'], scale_factor=scale_factor),
        'segmentation': zoom(entry['segmentation'].astype(float), scale_factor=scale_factor) >= 0.5,
        'pixel_spacing': np.array(entry['pixel_spacing']) / scale_factor,
        'label': entry['label'],
}
```

Same with `Transform`:

```python
class ZoomToConstant(Transform):
    _new_spacing: tuple
    
    def _scale_factor(pixel_spacing, _new_spacing):
        return np.array(pixel_spacing) / _new_spacing
    
    def image(image, _scale_factor):
        return zoom(image, scale_factor=_scale_factor)

    def segmentation(segmentation, _scale_factor):
        return zoom(segmentation.astype(float), scale_factor=_scale_factor) >= 0.5

    def pixel_spacing(pixel_spacing, _scale_factor):
        return np.array(pixel_spacing) / _scale_factor

    def label(label):
        return label
```

Here `_new_spacing` is a constant parameter, which can be passed while
calling the class:

```python
dataset = source >> ZoomToConstant(new_spacing=(2, 2))
```
Note the missing underscore in the argument.
