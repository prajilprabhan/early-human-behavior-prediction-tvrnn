from django.shortcuts import get_object_or_404, redirect, render

from .forms import VideoForm
from .models import Prediction
from ml.features import read_frames
from ml.features import extract, read_frames

def home(request):
    form = VideoForm(request.POST or None, request.FILES or None)
    if request.method == "POST" and form.is_valid():
        record = Prediction.objects.create(video=form.cleaned_data["video"])
        return redirect("result", pk=record.pk)
    return render(request, "behavior/home.html", {"form": form})


def result(request, pk):
    record = get_object_or_404(Prediction, pk=pk)
    features = extract(read_frames(record.video.path))
    return render(request, "behavior/result.html",
                  {"record": record, "shape": features.shape})