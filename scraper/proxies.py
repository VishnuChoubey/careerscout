import random
import logging
from typing import List, Optional
import aiohttp
import asyncio

logger = logging.getLogger(__name__)

class ProxyManager:
    def __init__(self):
        self.proxies = []
        self.current_index = 0
        self.proxy_timeout = 10
        self.max_retries = 3
    
    async def initialize(self):
        """Initialize proxy list (can be from API, file, or free proxy list)"""
        # In production, you would fetch from proxy provider API
        # For now, using a sample list
        self.proxies = [
            # Add your proxies here
            # Format: {"http": "http://user:pass@host:port", "https": "https://user:pass@host:port"}
        ]
        
        if not self.proxies:
            logger.warning("No proxies configured. Using direct connection.")
    
    def get_proxy(self) -> Optional[dict]:
        """Get next proxy in rotation"""
        if not self.proxies:
            return None
        
        proxy = self.proxies[self.current_index]
        self.current_index = (self.current_index + 1) % len(self.proxies)
        
        return proxy
    
    def get_random_proxy(self) -> Optional[dict]:
        """Get random proxy"""
        if not self.proxies:
            return None
        
        return random.choice(self.proxies)
    
    async def test_proxy(self, proxy: dict) -> bool:
        """Test if proxy is working"""
        try:
            timeout = aiohttp.ClientTimeout(total=self.proxy_timeout)
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.get(
                    "http://httpbin.org/ip",
                    proxy=proxy.get("http") if isinstance(proxy, dict) else proxy
                ) as response:
                    if response.status == 200:
                        logger.info(f"Proxy {proxy} is working")
                        return True
        except Exception as e:
            logger.warning(f"Proxy {proxy} failed: {e}")
        
        return False
    
    async def get_working_proxy(self) -> Optional[dict]:
        """Get a working proxy"""
        if not self.proxies:
            return None
        
        for _ in range(min(self.max_retries, len(self.proxies))):
            proxy = self.get_proxy()
            if await self.test_proxy(proxy):
                return proxy
        
        logger.error("No working proxies available")
        return None
    
    def add_proxy(self, proxy: dict):
        """Add a new proxy"""
        if proxy not in self.proxies:
            self.proxies.append(proxy)
            logger.info(f"Added proxy: {proxy}")
    
    def remove_proxy(self, proxy: dict):
        """Remove a proxy"""
        if proxy in self.proxies:
            self.proxies.remove(proxy)
            logger.info(f"Removed proxy: {proxy}")
    
    async def validate_all_proxies(self):
        """Validate all proxies and remove non-working ones"""
        valid_proxies = []
        
        for proxy in self.proxies:
            if await self.test_proxy(proxy):
                valid_proxies.append(proxy)
            else:
                logger.info(f"Removing non-working proxy: {proxy}")
        
        self.proxies = valid_proxies
        logger.info(f"Validated proxies. {len(self.proxies)} working proxies remaining.")