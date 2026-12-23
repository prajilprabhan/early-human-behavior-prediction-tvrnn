from django.contrib import messages
from django.shortcuts import get_object_or_404, redirect, render

from .forms import VideoForm
from .models import Prediction
from .services import predict_video


def home(request):
    form = VideoForm(request.POST or None, request.FILES or None)
    if request.method == "POST" and form.is_valid():
        record = Prediction.objects.create(
            video=form.cleaned_data["video"],
            observe_seconds=form.cleaned_data["observe"])
        try:
            result = predict_video(record.video.path, record.observe_seconds)
        except ValueError as error:                  # no model, unreadable video
            record.video.delete(save=False)
            record.delete()
            messages.error(request, str(error))
        else:
            record.behavior = result["label"]
            record.confidence = result["confidence"]
            record.early_seconds = result["early_seconds"]
            record.details = result
            record.save()
            return redirect("result", pk=record.pk)
    return render(request, "behavior/home.html", {"form": form})


def result(request, pk):
    record = get_object_or_404(Prediction, pk=pk)
    return render(request, "behavior/result.html",
                  {"record": record, "d": record.details})