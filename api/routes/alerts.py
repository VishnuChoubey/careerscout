from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from typing import List
import asyncio
import logging
from datetime import datetime, timedelta

from api.models.schemas import Alert, AlertCreate
from api.dependencies import get_current_active_user
from api.models.database import get_database
from alerts.scheduler import AlertScheduler
from alerts.email_service import EmailService

router = APIRouter()
logger = logging.getLogger(__name__)

@router.post("/", response_model=Alert)
async def create_alert(
    alert: AlertCreate,
    current_user = Depends(get_current_active_user)
):
    """
    Create a new job alert
    """
    db = await get_database()
    
    alert_dict = alert.dict()
    alert_dict["user_id"] = current_user.id
    alert_dict["created_at"] = datetime.utcnow()
    alert_dict["last_triggered"] = None
    
    result = await db["alerts"].insert_one(alert_dict)
    alert_dict["id"] = str(result.inserted_id)
    
    # Schedule the alert
    scheduler = AlertScheduler()
    await scheduler.schedule_alert(alert_dict)
    
    logger.info(f"Alert created for user {current_user.id}: {alert.name}")
    
    return Alert(**alert_dict)

@router.get("/", response_model=List[Alert])
async def get_user_alerts(
    active_only: bool = True,
    current_user = Depends(get_current_active_user)
):
    """
    Get all alerts for the current user
    """
    db = await get_database()
    
    query = {"user_id": current_user.id}
    if active_only:
        query["active"] = True
    
    cursor = db["alerts"].find(query).sort("created_at", -1)
    alerts = await cursor.to_list(length=100)
    
    return [Alert(**alert) for alert in alerts]

@router.get("/{alert_id}", response_model=Alert)
async def get_alert(
    alert_id: str,
    current_user = Depends(get_current_active_user)
):
    """
    Get a specific alert
    """
    db = await get_database()
    
    alert = await db["alerts"].find_one({
        "_id": alert_id,
        "user_id": current_user.id
    })
    
    if not alert:
        raise HTTPException(status_code=404, detail="Alert not found")
    
    return Alert(**alert)

@router.put("/{alert_id}", response_model=Alert)
async def update_alert(
    alert_id: str,
    alert_update: AlertCreate,
    current_user = Depends(get_current_active_user)
):
    """
    Update an existing alert
    """
    db = await get_database()
    
    # Check if alert exists and belongs to user
    existing_alert = await db["alerts"].find_one({
        "_id": alert_id,
        "user_id": current_user.id
    })
    
    if not existing_alert:
        raise HTTPException(status_code=404, detail="Alert not found")
    
    # Update alert
    update_data = alert_update.dict()
    update_data["updated_at"] = datetime.utcnow()
    
    await db["alerts"].update_one(
        {"_id": alert_id},
        {"$set": update_data}
    )
    
    # Reschedule the alert
    scheduler = AlertScheduler()
    updated_alert = {**existing_alert, **update_data}
    await scheduler.reschedule_alert(alert_id, updated_alert)
    
    # Fetch updated alert
    updated = await db["alerts"].find_one({"_id": alert_id})
    
    return Alert(**updated)

@router.delete("/{alert_id}")
async def delete_alert(
    alert_id: str,
    current_user = Depends(get_current_active_user)
):
    """
    Delete an alert
    """
    db = await get_database()
    
    result = await db["alerts"].delete_one({
        "_id": alert_id,
        "user_id": current_user.id
    })
    
    if result.deleted_count == 0:
        raise HTTPException(status_code=404, detail="Alert not found")
    
    # Remove from scheduler
    scheduler = AlertScheduler()
    await scheduler.remove_alert(alert_id)
    
    return {"message": "Alert deleted successfully"}

@router.post("/{alert_id}/trigger")
async def trigger_alert_manual(
    alert_id: str,
    background_tasks: BackgroundTasks,
    current_user = Depends(get_current_active_user)
):
    """
    Manually trigger an alert to check for new jobs
    """
    db = await get_database()
    
    alert = await db["alerts"].find_one({
        "_id": alert_id,
        "user_id": current_user.id
    })
    
    if not alert:
        raise HTTPException(status_code=404, detail="Alert not found")
    
    # Trigger in background
    background_tasks.add_task(execute_alert, alert)
    
    return {"message": "Alert triggered. You will receive email if new jobs are found."}

@router.post("/{alert_id}/enable")
async def enable_alert(
    alert_id: str,
    current_user = Depends(get_current_active_user)
):
    """
    Enable a disabled alert
    """
    return await _toggle_alert(alert_id, current_user, True)

@router.post("/{alert_id}/disable")
async def disable_alert(
    alert_id: str,
    current_user = Depends(get_current_active_user)
):
    """
    Disable an alert
    """
    return await _toggle_alert(alert_id, current_user, False)

async def _toggle_alert(alert_id: str, current_user, enable: bool):
    """Toggle alert active status"""
    db = await get_database()
    
    result = await db["alerts"].update_one(
        {
            "_id": alert_id,
            "user_id": current_user.id
        },
        {
            "$set": {"active": enable, "updated_at": datetime.utcnow()}
        }
    )
    
    if result.modified_count == 0:
        raise HTTPException(status_code=404, detail="Alert not found")
    
    scheduler = AlertScheduler()
    if enable:
        # Get alert and reschedule
        alert = await db["alerts"].find_one({"_id": alert_id})
        await scheduler.schedule_alert(alert)
    else:
        await scheduler.remove_alert(alert_id)
    
    status = "enabled" if enable else "disabled"
    return {"message": f"Alert {status} successfully"}

async def execute_alert(alert: dict):
    """Execute an alert and send notifications"""
    try:
        logger.info(f"Executing alert: {alert['name']}")
        
        db = await get_database()
        
        # Find new jobs matching the alert criteria
        query = {
            "status": "active",
            "posted_date": {"$gte": datetime.utcnow() - timedelta(days=7)}
        }
        
        # Add keyword filters
        if alert.get("keywords"):
            query["$text"] = {"$search": " ".join(alert["keywords"])}
        
        # Add location filters
        if alert.get("locations"):
            query["location"] = {"$in": alert["locations"]}
        
        # Add job type filters
        if alert.get("job_types"):
            query["job_type"] = {"$in": alert["job_types"]}
        
        # Add experience level filters
        if alert.get("experience_levels"):
            query["experience_level"] = {"$in": alert["experience_levels"]}
        
        # Exclude jobs already sent in previous alerts
        last_triggered = alert.get("last_triggered")
        if last_triggered:
            query["posted_date"] = {"$gte": last_triggered}
        
        cursor = db["jobs"].find(query).limit(20)
        new_jobs = await cursor.to_list(length=20)
        
        if new_jobs:
            # Get user details
            user = await db["users"].find_one({"_id": alert["user_id"]})
            
            if user and user.get("email"):
                # Send email notification
                email_service = EmailService()
                await email_service.send_job_alert(
                    to_email=user["email"],
                    user_name=user.get("full_name", user.get("username")),
                    alert_name=alert["name"],
                    jobs=new_jobs
                )
                
                logger.info(f"Sent alert email for {len(new_jobs)} new jobs")
            
            # Update last_triggered timestamp
            await db["alerts"].update_one(
                {"_id": alert["_id"]},
                {"$set": {"last_triggered": datetime.utcnow()}}
            )
        else:
            logger.info(f"No new jobs found for alert: {alert['name']}")
            
    except Exception as e:
        logger.error(f"Error executing alert {alert.get('name')}: {e}")