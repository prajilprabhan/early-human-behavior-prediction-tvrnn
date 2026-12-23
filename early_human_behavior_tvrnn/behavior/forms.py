from django import forms
from django.core.validators import FileExtensionValidator


class VideoForm(forms.Form):
    video = forms.FileField(
        validators=[FileExtensionValidator(["mp4", "avi", "mov", "mkv", "webm"])])
    observe = forms.IntegerField(
        min_value=1, max_value=6, initial=3,
        label="Seconds of the video the model may see (1 to 6)")