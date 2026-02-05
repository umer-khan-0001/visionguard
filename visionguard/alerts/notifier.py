"""
Alert System Module
Handles safety violation alerts and notifications
"""

import requests
from typing import List, Dict, Optional
from datetime import datetime, timedelta
from loguru import logger

from visionguard.utils.config import Config


class AlertNotifier:
    """
    Alert notification system for safety violations
    
    Supports:
    - Email notifications (SendGrid)
    - SMS alerts (Twilio)
    - Webhook callbacks
    - Alert cooldown/throttling
    - Severity-based routing
    """
    
    def __init__(self, config: Config = None):
        """
        Initialize alert notifier
        
        Args:
            config: Configuration instance
        """
        self.config = config or Config()
        self.enabled = self.config.get("alert_enabled", True)
        self.cooldown = self.config.get("alert_cooldown", 300)  # seconds
        
        # Track last alert time per violation type
        self.last_alert_time: Dict[str, datetime] = {}
        
        logger.info(f"AlertNotifier initialized (enabled={self.enabled}, cooldown={self.cooldown}s)")
    
    def send_alert(
        self,
        violation_type: str,
        severity: str,
        details: Dict,
        force: bool = False
    ) -> bool:
        """
        Send alert notification
        
        Args:
            violation_type: Type of violation
            severity: Severity level (low, medium, high, critical)
            details: Violation details
            force: Force send even within cooldown period
            
        Returns:
            True if alert was sent
        """
        if not self.enabled:
            logger.debug("Alerts disabled, skipping")
            return False
        
        # Check cooldown
        if not force and not self._check_cooldown(violation_type):
            logger.debug(f"Alert throttled: {violation_type}")
            return False
        
        # Prepare alert message
        message = self._format_alert_message(violation_type, severity, details)
        
        # Send via configured channels
        success = False
        
        # Email
        if self.config.get("sendgrid_api_key"):
            success = self._send_email(message, severity) or success
        
        # SMS
        if self.config.get("twilio_account_sid"):
            success = self._send_sms(message, severity) or success
        
        # Webhook
        webhook_url = self.config.get("webhook_url")
        if webhook_url:
            success = self._send_webhook(webhook_url, violation_type, severity, details) or success
        
        # Update last alert time
        if success:
            self.last_alert_time[violation_type] = datetime.now()
            logger.warning(f"ALERT SENT: {violation_type} ({severity})")
        
        return success
    
    def _check_cooldown(self, violation_type: str) -> bool:
        """Check if cooldown period has elapsed"""
        if violation_type not in self.last_alert_time:
            return True
        
        elapsed = (datetime.now() - self.last_alert_time[violation_type]).total_seconds()
        return elapsed >= self.cooldown
    
    def _format_alert_message(
        self,
        violation_type: str,
        severity: str,
        details: Dict
    ) -> str:
        """Format alert message"""
        return f"""
VisionGuard Safety Alert

Violation Type: {violation_type}
Severity: {severity.upper()}
Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Confidence: {details.get('confidence', 0):.2%}
Location: {details.get('location', 'Unknown')}

Details: {details.get('description', 'No additional details')}

This is an automated alert from VisionGuard Industrial Safety Monitoring System.
        """.strip()
    
    def _send_email(self, message: str, severity: str) -> bool:
        """Send email alert via SendGrid"""
        try:
            import sendgrid
            from sendgrid.helpers.mail import Mail, Email, To, Content
            
            sg = sendgrid.SendGridAPIClient(api_key=self.config.get("sendgrid_api_key"))
            
            from_email = Email(self.config.get("alert_email_from"))
            to_email = To(self.config.get("alert_email_to"))
            subject = f"[{severity.upper()}] VisionGuard Safety Alert"
            content = Content("text/plain", message)
            
            mail = Mail(from_email, to_email, subject, content)
            response = sg.client.mail.send.post(request_body=mail.get())
            
            logger.info(f"Email alert sent: {response.status_code}")
            return response.status_code == 202
            
        except Exception as e:
            logger.error(f"Failed to send email: {e}")
            return False
    
    def _send_sms(self, message: str, severity: str) -> bool:
        """Send SMS alert via Twilio"""
        try:
            from twilio.rest import Client
            
            client = Client(
                self.config.get("twilio_account_sid"),
                self.config.get("twilio_auth_token")
            )
            
            sms_message = client.messages.create(
                body=f"[{severity.upper()}] {message[:160]}",
                from_=self.config.get("twilio_phone_from"),
                to=self.config.get("twilio_phone_to")
            )
            
            logger.info(f"SMS alert sent: {sms_message.sid}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to send SMS: {e}")
            return False
    
    def _send_webhook(
        self,
        url: str,
        violation_type: str,
        severity: str,
        details: Dict
    ) -> bool:
        """Send webhook notification"""
        try:
            payload = {
                "event": "safety_violation",
                "violation_type": violation_type,
                "severity": severity,
                "timestamp": datetime.now().isoformat(),
                "details": details
            }
            
            response = requests.post(
                url,
                json=payload,
                headers={"Content-Type": "application/json"},
                timeout=5
            )
            
            response.raise_for_status()
            logger.info(f"Webhook alert sent: {url}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to send webhook: {e}")
            return False
    
    def add_webhook(self, url: str, events: Optional[List[str]] = None):
        """Register a webhook URL for alerts"""
        self.config.set("webhook_url", url)
        logger.info(f"Webhook registered: {url}")
    
    def clear_cooldowns(self):
        """Clear all cooldown timers"""
        self.last_alert_time.clear()
        logger.info("Alert cooldowns cleared")
