# Health Analytics Dashboard - Procfile for Heroku deployment
# This file defines the process types for the application

web: gunicorn --worker-tmp-dir /dev/shm --workers 2 --threads 4 --worker-class gthread --timeout 120 --bind 0.0.0.0:$PORT app:app

worker: python worker.py

# Uncomment for Redis cache
# redis: redis-server

# Uncomment for scheduled tasks
# clock: python clock.py

# Health check endpoint (used by load balancers)
healthcheck: curl -f http://localhost:$PORT/health || exit 1

# Database migrations (run on first deploy)
release: python manage.py db upgrade

# Static file collection (for production)
# collectstatic: python manage.py collectstatic --noinput

# Cache warmup (optional)
# warmup: python warmup.py