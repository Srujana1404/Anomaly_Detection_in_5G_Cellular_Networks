"""
WSGI config for Anomaly_Detection_in_5G_Cellular_Networks project.

It exposes the WSGI callable as a module-level variable named ``application``.

For more information on this file, see
https://docs.djangoproject.com/en/4.2/howto/deployment/wsgi/
"""

import os

from django.core.wsgi import get_wsgi_application

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'Anomaly_Detection_in_5G_Cellular_Networks.settings')

application = get_wsgi_application()
