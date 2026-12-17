from django import forms
from django.core.validators import FileExtensionValidator


class VideoForm(forms.Form):
    video = forms.FileField(
        validators=[FileExtensionValidator(["mp4", "avi", "mov", "mkv", "webm"])])