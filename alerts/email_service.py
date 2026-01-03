import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import logging
from typing import List, Dict, Any
import os
from datetime import datetime
import jinja2

logger = logging.getLogger(__name__)

class EmailService:
    def __init__(self):
        self.smtp_server = os.getenv("SMTP_SERVER", "smtp.gmail.com")
        self.smtp_port = int(os.getenv("SMTP_PORT", 587))
        self.email_user = os.getenv("EMAIL_USER")
        self.email_password = os.getenv("EMAIL_PASSWORD")
        self.template_loader = jinja2.FileSystemLoader(searchpath="./templates")
        self.template_env = jinja2.Environment(loader=self.template_loader)
        
        # Validate configuration
        if not all([self.email_user, self.email_password]):
            logger.warning("Email credentials not configured. Email service will not work.")
    
    async def send_job_alert(
        self, 
        to_email: str, 
        user_name: str, 
        alert_name: str,
        jobs: List[Dict]
    ) -> bool:
        """
        Send job alert email
        """
        if not jobs:
            logger.info(f"No jobs to send for alert '{alert_name}' to {to_email}")
            return False
        
        try:
            # Prepare email content
            subject = f"🔔 Job Alert: {len(jobs)} New Jobs Matching '{alert_name}'"
            
            # Render HTML template
            html_content = self._render_job_alert_template(
                user_name=user_name,
                alert_name=alert_name,
                jobs=jobs,
                date=datetime.now().strftime("%B %d, %Y")
            )
            
            # Send email
            success = await self._send_email(
                to_email=to_email,
                subject=subject,
                html_content=html_content
            )
            
            if success:
                logger.info(f"Sent job alert email to {to_email} with {len(jobs)} jobs")
            else:
                logger.error(f"Failed to send job alert email to {to_email}")
            
            return success
            
        except Exception as e:
            logger.error(f"❌ Error sending job alert email: {e}")
            return False
    
    async def send_welcome_email(self, to_email: str, user_name: str) -> bool:
        """
        Send welcome email to new users
        """
        try:
            subject = "🎉 Welcome to JobSpy - Start Your Job Search Journey!"
            
            html_content = f"""
            <html>
            <body>
                <h2>Welcome to JobSpy, {user_name}!</h2>
                <p>We're excited to have you on board. Get ready to discover amazing job opportunities tailored just for you.</p>
                
                <h3>Getting Started:</h3>
                <ul>
                    <li>Complete your profile to get personalized recommendations</li>
                    <li>Set up job alerts for your preferred positions</li>
                    <li>Explore trending jobs in your field</li>
                    <li>Use our AI-powered search to find perfect matches</li>
                </ul>
                
                <p>If you have any questions, feel free to reach out to our support team.</p>
                
                <p>Best regards,<br>The JobSpy Team</p>
            </body>
            </html>
            """
            
            success = await self._send_email(to_email, subject, html_content)
            
            if success:
                logger.info(f"Sent welcome email to {to_email}")
            else:
                logger.error(f"Failed to send welcome email to {to_email}")
            
            return success
            
        except Exception as e:
            logger.error(f"❌ Error sending welcome email: {e}")
            return False
    
    async def send_password_reset_email(self, to_email: str, reset_token: str) -> bool:
        """
        Send password reset email
        """
        try:
            reset_link = f"{os.getenv('FRONTEND_URL', 'http://localhost:3000')}/reset-password?token={reset_token}"
            
            subject = "🔐 JobSpy - Password Reset Request"
            
            html_content = f"""
            <html>
            <body>
                <h2>Password Reset Request</h2>
                <p>We received a request to reset your password. Click the link below to set a new password:</p>
                
                <p><a href="{reset_link}" style="background-color: #4CAF50; color: white; padding: 10px 20px; text-decoration: none; border-radius: 5px;">Reset Password</a></p>
                
                <p>If you didn't request this, you can safely ignore this email.</p>
                
                <p>This link will expire in 1 hour for security reasons.</p>
                
                <p>Best regards,<br>The JobSpy Team</p>
            </body>
            </html>
            """
            
            success = await self._send_email(to_email, subject, html_content)
            
            if success:
                logger.info(f"Sent password reset email to {to_email}")
            else:
                logger.error(f"Failed to send password reset email to {to_email}")
            
            return success
            
        except Exception as e:
            logger.error(f"❌ Error sending password reset email: {e}")
            return False
    
    async def send_weekly_digest(self, to_email: str, user_name: str, digest_data: Dict) -> bool:
        """
        Send weekly job digest
        """
        try:
            subject = f"📊 Your Weekly Job Digest - {datetime.now().strftime('%B %d, %Y')}"
            
            # Render template
            html_content = self._render_weekly_digest_template(
                user_name=user_name,
                digest_data=digest_data,
                date=datetime.now().strftime("%B %d, %Y")
            )
            
            success = await self._send_email(to_email, subject, html_content)
            
            if success:
                logger.info(f"Sent weekly digest to {to_email}")
            else:
                logger.error(f"Failed to send weekly digest to {to_email}")
            
            return success
            
        except Exception as e:
            logger.error(f"❌ Error sending weekly digest: {e}")
            return False
    
    async def _send_email(self, to_email: str, subject: str, html_content: str) -> bool:
        """
        Send email using SMTP
        """
        if not all([self.email_user, self.email_password]):
            logger.error("Email credentials not configured")
            return False
        
        try:
            # Create message
            msg = MIMEMultipart('alternative')
            msg['Subject'] = subject
            msg['From'] = self.email_user
            msg['To'] = to_email
            
            # Create plain text version
            text_content = self._html_to_text(html_content)
            
            # Attach both HTML and plain text
            part1 = MIMEText(text_content, 'plain')
            part2 = MIMEText(html_content, 'html')
            
            msg.attach(part1)
            msg.attach(part2)
            
            # Connect to SMTP server and send
            with smtplib.SMTP(self.smtp_server, self.smtp_port) as server:
                server.starttls()
                server.login(self.email_user, self.email_password)
                server.send_message(msg)
            
            return True
            
        except Exception as e:
            logger.error(f"❌ SMTP error: {e}")
            return False
    
    def _render_job_alert_template(self, **context) -> str:
        """
        Render job alert HTML template
        """
        try:
            template = self.template_env.get_template('job_alert.html')
            return template.render(**context)
        except:
            # Fallback template if file doesn't exist
            return self._create_fallback_job_alert_template(**context)
    
    def _render_weekly_digest_template(self, **context) -> str:
        """
        Render weekly digest HTML template
        """
        try:
            template = self.template_env.get_template('weekly_digest.html')
            return template.render(**context)
        except:
            # Fallback template
            return self._create_fallback_weekly_digest_template(**context)
    
    def _create_fallback_job_alert_template(self, **context) -> str:
        """Create fallback job alert template"""
        jobs = context.get('jobs', [])
        
        html = f"""
        <html>
        <head>
            <style>
                body {{ font-family: Arial, sans-serif; line-height: 1.6; color: #333; }}
                .container {{ max-width: 600px; margin: 0 auto; padding: 20px; }}
                .header {{ background-color: #4CAF50; color: white; padding: 20px; text-align: center; }}
                .job-card {{ border: 1px solid #ddd; padding: 15px; margin: 15px 0; border-radius: 5px; }}
                .job-title {{ color: #2c3e50; font-size: 18px; font-weight: bold; }}
                .company {{ color: #7f8c8d; font-size: 16px; }}
                .location {{ color: #95a5a6; }}
                .salary {{ color: #27ae60; font-weight: bold; }}
                .apply-btn {{ background-color: #3498db; color: white; padding: 10px 15px; text-decoration: none; border-radius: 3px; display: inline-block; margin-top: 10px; }}
                .footer {{ margin-top: 30px; padding-top: 20px; border-top: 1px solid #ddd; color: #7f8c8d; font-size: 12px; }}
            </style>
        </head>
        <body>
            <div class="container">
                <div class="header">
                    <h1>🔔 New Job Alerts</h1>
                    <p>Hello {context.get('user_name', 'there')}!</p>
                    <p>We found {len(jobs)} new jobs matching "{context.get('alert_name', 'your criteria')}"</p>
                </div>
                
                <p>Here are your personalized job recommendations:</p>
        """
        
        for i, job in enumerate(jobs[:10]):  # Limit to 10 jobs
            salary_text = ""
            if job.get('salary_min') and job.get('salary_max'):
                salary_text = f"💰 ${job['salary_min']:,.0f} - ${job['salary_max']:,.0f}"
            elif job.get('salary_min'):
                salary_text = f"💰 From ${job['salary_min']:,.0f}"
            
            html += f"""
                <div class="job-card">
                    <div class="job-title">{job.get('title', 'Unknown Position')}</div>
                    <div class="company">{job.get('company', 'Unknown Company')}</div>
                    <div class="location">📍 {job.get('location', 'Location not specified')}</div>
                    <div class="salary">{salary_text}</div>
                    <p>{job.get('description', '')[:200]}...</p>
                    <a href="{job.get('url', '#')}" class="apply-btn" target="_blank">View & Apply</a>
                </div>
            """
        
        html += f"""
                <p><strong>View all {len(jobs)} jobs in your dashboard.</strong></p>
                
                <div class="footer">
                    <p>You received this email because you subscribed to job alerts on JobSpy.</p>
                    <p>To manage your alerts or unsubscribe, visit your account settings.</p>
                    <p>© {datetime.now().year} JobSpy. All rights reserved.</p>
                </div>
            </div>
        </body>
        </html>
        """
        
        return html
    
    def _create_fallback_weekly_digest_template(self, **context) -> str:
        """Create fallback weekly digest template"""
        return f"""
        <html>
        <body>
            <h2>📊 Your Weekly Job Digest</h2>
            <p>Hello {context.get('user_name', 'there')}!</p>
            <p>Here's your weekly summary of job market activity:</p>
            
            <h3>Market Overview</h3>
            <ul>
                <li>New jobs posted this week: {context.get('digest_data', {}).get('new_jobs', 0)}</li>
                <li>Top trending skills: {', '.join(context.get('digest_data', {}).get('trending_skills', []))}</li>
                <li>Average salary range: ${context.get('digest_data', {}).get('avg_salary_min', 0):,.0f} - ${context.get('digest_data', {}).get('avg_salary_max', 0):,.0f}</li>
            </ul>
            
            <h3>Recommended Jobs</h3>
            <p>Based on your profile, we recommend checking out these new opportunities.</p>
            
            <p>Login to your account to see full details and apply!</p>
            
            <p>Best regards,<br>The JobSpy Team</p>
        </body>
        </html>
        """
    
    def _html_to_text(self, html: str) -> str:
        """Convert HTML to plain text (simplified)"""
        import re
        # Remove HTML tags
        text = re.sub(r'<[^>]+>', '', html)
        # Replace multiple spaces/newlines
        text = re.sub(r'\s+', ' ', text)
        # Decode HTML entities
        import html
        text = html.unescape(text)
        return text.strip()

# Global instance
email_service = EmailService()