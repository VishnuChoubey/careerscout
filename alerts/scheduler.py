import asyncio
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import redis
from celery import Celery
from celery.schedules import crontab
import os

logger = logging.getLogger(__name__)

class AlertScheduler:
    def __init__(self):
        self.redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
        self.celery_app = None
        self._initialize_celery()
    
    def _initialize_celery(self):
        """Initialize Celery for task scheduling"""
        self.celery_app = Celery(
            'jobspy_alerts',
            broker=self.redis_url,
            backend=self.redis_url,
            include=['alerts.scheduler']
        )
        
        # Configure Celery
        self.celery_app.conf.update(
            task_serializer='json',
            accept_content=['json'],
            result_serializer='json',
            timezone='UTC',
            enable_utc=True,
            beat_schedule=self._get_beat_schedule(),
            beat_scheduler='redbeat.RedBeatScheduler',
            redbeat_redis_url=self.redis_url,
            redbeat_key_prefix='redbeat:',
            task_routes={
                'alerts.scheduler.execute_all_alerts': {'queue': 'alerts'},
                'alerts.scheduler.execute_specific_alert': {'queue': 'alerts'},
            }
        )
        
        logger.info("✅ Celery scheduler initialized")
    
    def _get_beat_schedule(self) -> Dict:
        """Get the Celery beat schedule"""
        return {
            'execute-daily-alerts': {
                'task': 'alerts.scheduler.execute_all_alerts',
                'schedule': crontab(hour=8, minute=0),  # 8 AM UTC daily
                'args': ('daily',)
            },
            'execute-weekly-alerts': {
                'task': 'alerts.scheduler.execute_all_alerts',
                'schedule': crontab(hour=8, minute=0, day_of_week='monday'),
                'args': ('weekly',)
            },
            'cleanup-old-jobs': {
                'task': 'alerts.scheduler.cleanup_old_jobs',
                'schedule': timedelta(days=1)
            }
        }
    
    async def schedule_alert(self, alert: Dict):
        """Schedule a new alert"""
        try:
            alert_id = str(alert.get("_id"))
            frequency = alert.get("frequency", "daily")
            
            if frequency == "realtime":
                # Real-time alerts would be handled differently
                # For now, schedule as daily
                frequency = "daily"
            
            # Create a periodic task for this alert
            schedule = self._get_frequency_schedule(frequency)
            
            task_name = f'alert-{alert_id}'
            
            self.celery_app.conf.beat_schedule[task_name] = {
                'task': 'alerts.scheduler.execute_specific_alert',
                'schedule': schedule,
                'args': (alert_id,),
                'kwargs': {}
            }
            
            logger.info(f"Scheduled alert {alert_id} with frequency {frequency}")
            
        except Exception as e:
            logger.error(f"❌ Error scheduling alert: {e}")
    
    async def reschedule_alert(self, alert_id: str, alert: Dict):
        """Reschedule an existing alert"""
        await self.remove_alert(alert_id)
        await self.schedule_alert(alert)
    
    async def remove_alert(self, alert_id: str):
        """Remove an alert from the schedule"""
        try:
            task_name = f'alert-{alert_id}'
            
            if task_name in self.celery_app.conf.beat_schedule:
                del self.celery_app.conf.beat_schedule[task_name]
                logger.info(f"Removed alert {alert_id} from schedule")
            else:
                logger.warning(f"Alert {alert_id} not found in schedule")
                
        except Exception as e:
            logger.error(f"❌ Error removing alert: {e}")
    
    def _get_frequency_schedule(self, frequency: str):
        """Get Celery schedule based on frequency"""
        if frequency == "hourly":
            return timedelta(hours=1)
        elif frequency == "twice_daily":
            return crontab(hour='8,20', minute=0)  # 8 AM and 8 PM
        elif frequency == "weekly":
            return crontab(hour=8, minute=0, day_of_week='monday')
        elif frequency == "monthly":
            return crontab(hour=8, minute=0, day_of_month=1)
        else:  # daily (default)
            return crontab(hour=8, minute=0)
    
    async def execute_alert_now(self, alert_id: str):
        """Execute an alert immediately"""
        try:
            from api.routes.alerts import execute_alert
            from api.models.database import get_database
            
            db = await get_database()
            alert = await db["alerts"].find_one({"_id": alert_id})
            
            if alert:
                await execute_alert(alert)
                return True
            else:
                logger.error(f"Alert {alert_id} not found")
                return False
                
        except Exception as e:
            logger.error(f"❌ Error executing alert {alert_id}: {e}")
            return False
    
    async def get_scheduled_alerts(self) -> List[Dict]:
        """Get all scheduled alerts"""
        try:
            schedule = self.celery_app.conf.beat_schedule
            alerts = []
            
            for task_name, task_config in schedule.items():
                if task_name.startswith('alert-'):
                    alert_id = task_name.replace('alert-', '')
                    alerts.append({
                        'alert_id': alert_id,
                        'schedule': str(task_config['schedule']),
                        'next_run': self._get_next_run_time(task_config['schedule'])
                    })
            
            return alerts
            
        except Exception as e:
            logger.error(f"❌ Error getting scheduled alerts: {e}")
            return []
    
    def _get_next_run_time(self, schedule):
        """Calculate next run time for a schedule"""
        # This is simplified - in production use Celery's scheduler
        return "Soon"
    
    def start_scheduler(self):
        """Start the Celery beat scheduler"""
        try:
            # This would typically be run in a separate process
            # For now, we'll just log
            logger.info("Alert scheduler ready. Run 'celery -A alerts.scheduler beat' to start.")
            
        except Exception as e:
            logger.error(f"❌ Error starting scheduler: {e}")

# Celery tasks
@celery_app.task
def execute_all_alerts(frequency: str):
    """Celery task to execute all alerts of a specific frequency"""
    try:
        import asyncio
        from api.models.database import get_database
        
        # Create async context
        loop = asyncio.get_event_loop()
        if loop.is_closed():
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
        
        async def _execute():
            db = await get_database()
            
            # Find alerts matching the frequency
            query = {"frequency": frequency, "active": True}
            cursor = db["alerts"].find(query)
            alerts = await cursor.to_list(length=1000)
            
            from api.routes.alerts import execute_alert
            
            # Execute each alert
            for alert in alerts:
                try:
                    await execute_alert(alert)
                except Exception as e:
                    logger.error(f"Error executing alert {alert.get('_id')}: {e}")
                    continue
        
        loop.run_until_complete(_execute())
        
        logger.info(f"Executed all {frequency} alerts")
        return f"Executed {len(alerts)} {frequency} alerts"
        
    except Exception as e:
        logger.error(f"❌ Error in execute_all_alerts task: {e}")
        return f"Error: {str(e)}"

@celery_app.task
def execute_specific_alert(alert_id: str):
    """Celery task to execute a specific alert"""
    try:
        import asyncio
        from api.models.database import get_database
        
        loop = asyncio.get_event_loop()
        if loop.is_closed():
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
        
        async def _execute():
            db = await get_database()
            alert = await db["alerts"].find_one({"_id": alert_id})
            
            if alert and alert.get("active", True):
                from api.routes.alerts import execute_alert
                await execute_alert(alert)
                return True
            return False
        
        success = loop.run_until_complete(_execute())
        
        if success:
            logger.info(f"Executed alert {alert_id}")
            return f"Alert {alert_id} executed successfully"
        else:
            logger.warning(f"Alert {alert_id} not found or inactive")
            return f"Alert {alert_id} not found or inactive"
        
    except Exception as e:
        logger.error(f"❌ Error in execute_specific_alert task: {e}")
        return f"Error: {str(e)}"

@celery_app.task
def cleanup_old_jobs():
    """Clean up old jobs from the database"""
    try:
        import asyncio
        from datetime import datetime, timedelta
        from api.models.database import get_database
        
        loop = asyncio.get_event_loop()
        if loop.is_closed():
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
        
        async def _cleanup():
            db = await get_database()
            
            # Mark jobs older than 60 days as expired
            cutoff_date = datetime.utcnow() - timedelta(days=60)
            
            result = await db["jobs"].update_many(
                {
                    "posted_date": {"$lt": cutoff_date},
                    "status": "active"
                },
                {
                    "$set": {"status": "expired", "updated_at": datetime.utcnow()}
                }
            )
            
            # Also remove from vector store
            from rag.vector_store import vector_store
            
            expired_jobs = await db["jobs"].find(
                {"status": "expired", "embedding_id": {"$ne": None}}
            ).to_list(length=1000)
            
            for job in expired_jobs:
                try:
                    await vector_store.delete_job(str(job["_id"]))
                except:
                    pass
            
            logger.info(f"Marked {result.modified_count} jobs as expired")
            return result.modified_count
        
        count = loop.run_until_complete(_cleanup())
        return f"Cleaned up {count} old jobs"
        
    except Exception as e:
        logger.error(f"❌ Error in cleanup_old_jobs task: {e}")
        return f"Error: {str(e)}"

# Global instance
alert_scheduler = AlertScheduler()