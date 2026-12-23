from django.db import models


class Prediction(models.Model):
    video = models.FileField(upload_to="videos/")
    created = models.DateTimeField(auto_now_add=True)
    observe_seconds = models.PositiveSmallIntegerField(default=3)
    behavior = models.CharField(max_length=100, blank=True, default="")
    confidence = models.FloatField(default=0)
    early_seconds = models.FloatField(null=True, blank=True)
    details = models.JSONField(default=dict)