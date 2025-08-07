"""
Business Intelligence
Advanced business intelligence and analytics for weather monitoring systems.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import asyncio
import logging
import json
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)

class BusinessIntelligence:
    """Business intelligence and KPI analytics for weather monitoring."""
    
    def __init__(self, config_path: Optional[str] = None):
        """Initialize the business intelligence system."""
        self.config_path = config_path or "config/bi/bi_config.json"
        self.config = self._load_config()
        
        # KPI definitions
        self.kpis = self._load_kpi_definitions()
        
        # Historical data cache
        self.kpi_history: Dict[str, List[Dict]] = {}
        self.benchmarks: Dict[str, float] = {}
        
        # Alert thresholds
        self.alert_thresholds = self.config.get("alert_thresholds", {})
        
        logger.info("BusinessIntelligence initialized")
    
    def _load_config(self) -> Dict[str, Any]:
        """Load business intelligence configuration."""
        try:
            if Path(self.config_path).exists():
                with open(self.config_path, 'r') as f:
                    return json.load(f)
            else:
                return self._get_default_config()
        except Exception as e:
            logger.warning(f"Failed to load BI config: {e}, using defaults")
            return self._get_default_config()
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default business intelligence configuration."""
        return {
            "reporting_periods": {
                "daily": {"hours": 24},
                "weekly": {"days": 7},
                "monthly": {"days": 30},
                "quarterly": {"days": 90},
                "yearly": {"days": 365}
            },
            "kpi_settings": {
                "data_quality_threshold": 0.95,
                "uptime_target": 0.999,
                "response_time_target": 1.0,
                "accuracy_target": 0.95,
                "coverage_target": 0.98
            },
            "alert_thresholds": {
                "data_quality": {"critical": 0.85, "warning": 0.90},
                "uptime": {"critical": 0.95, "warning": 0.98},
                "accuracy": {"critical": 0.85, "warning": 0.90},
                "response_time": {"critical": 5.0, "warning": 2.0}
            },
            "dashboard_settings": {
                "refresh_interval": 300,
                "max_history_points": 1000,
                "trend_analysis_period": 30
            },
            "export_settings": {
                "formats": ["json", "csv", "excel"],
                "include_trends": True,
                "include_forecasts": True
            }
        }
    
    def _load_kpi_definitions(self) -> Dict[str, Dict[str, Any]]:
        """Load KPI definitions and calculations."""
        return {
            "system_uptime": {
                "name": "System Uptime",
                "description": "Percentage of time the weather monitoring system is operational",
                "unit": "percentage",
                "target": self.config["kpi_settings"]["uptime_target"],
                "calculation": "uptime_hours / total_hours * 100"
            },
            "data_quality": {
                "name": "Data Quality",
                "description": "Percentage of valid, complete weather data points",
                "unit": "percentage",
                "target": self.config["kpi_settings"]["data_quality_threshold"],
                "calculation": "valid_data_points / total_data_points * 100"
            },
            "sensor_accuracy": {
                "name": "Sensor Accuracy",
                "description": "Average accuracy of weather sensor measurements",
                "unit": "percentage",
                "target": self.config["kpi_settings"]["accuracy_target"],
                "calculation": "sum(accuracy_scores) / sensor_count * 100"
            },
            "response_time": {
                "name": "System Response Time",
                "description": "Average time for system to respond to requests",
                "unit": "seconds",
                "target": self.config["kpi_settings"]["response_time_target"],
                "calculation": "sum(response_times) / request_count"
            },
            "geographical_coverage": {
                "name": "Geographical Coverage",
                "description": "Percentage of target area covered by active sensors",
                "unit": "percentage",
                "target": self.config["kpi_settings"]["coverage_target"],
                "calculation": "covered_area / total_target_area * 100"
            },
            "forecast_accuracy": {
                "name": "Forecast Accuracy",
                "description": "Accuracy of weather forecasts vs actual conditions",
                "unit": "percentage",
                "target": 0.85,
                "calculation": "correct_forecasts / total_forecasts * 100"
            },
            "alert_effectiveness": {
                "name": "Alert Effectiveness",
                "description": "Percentage of weather alerts that were actionable/accurate",
                "unit": "percentage",
                "target": 0.90,
                "calculation": "actionable_alerts / total_alerts * 100"
            },
            "user_satisfaction": {
                "name": "User Satisfaction",
                "description": "Average user satisfaction score for weather services",
                "unit": "score",
                "target": 4.0,
                "calculation": "sum(satisfaction_scores) / user_count"
            }
        }
    
    def calculate_kpis(self, data: pd.DataFrame, period: str = "daily") -> Dict[str, Any]:
        """Calculate KPIs for the specified period."""
        
        kpi_results = {
            "calculation_timestamp": datetime.now().isoformat(),
            "period": period,
            "period_config": self.config["reporting_periods"].get(period, {}),
            "kpis": {},
            "summary": {},
            "alerts": []
        }
        
        # Calculate each KPI
        for kpi_id, kpi_config in self.kpis.items():
            try:
                kpi_value = self._calculate_individual_kpi(kpi_id, data, period)
                
                kpi_result = {
                    "name": kpi_config["name"],
                    "value": kpi_value,
                    "unit": kpi_config["unit"],
                    "target": kpi_config["target"],
                    "performance": self._calculate_performance(kpi_value, kpi_config["target"], kpi_config["unit"]),
                    "status": self._get_kpi_status(kpi_id, kpi_value),
                    "trend": self._calculate_kpi_trend(kpi_id, kpi_value)
                }
                
                kpi_results["kpis"][kpi_id] = kpi_result
                
                # Check for alerts
                alert = self._check_kpi_alert(kpi_id, kpi_value)
                if alert:
                    kpi_results["alerts"].append(alert)
                
            except Exception as e:
                logger.warning(f"Failed to calculate KPI {kpi_id}: {e}")
                kpi_results["kpis"][kpi_id] = {
                    "name": kpi_config["name"],
                    "value": None,
                    "error": str(e)
                }
        
        # Generate summary
        kpi_results["summary"] = self._generate_kpi_summary(kpi_results["kpis"])
        
        # Update history
        self._update_kpi_history(kpi_results)
        
        return kpi_results
    
    def _calculate_individual_kpi(self, kpi_id: str, data: pd.DataFrame, period: str) -> float:
        """Calculate individual KPI value."""
        
        if kpi_id == "system_uptime":
            # Simulate uptime calculation
            total_hours = len(data)
            # Assume system is up if we have data
            uptime_hours = len(data.dropna())
            return (uptime_hours / total_hours * 100) if total_hours > 0 else 0
        
        elif kpi_id == "data_quality":
            # Calculate data completeness and validity
            total_points = len(data)
            if total_points == 0:
                return 0
            
            # Count valid data points (non-null, within reasonable ranges)
            valid_count = 0
            for col in ['temperature', 'humidity', 'pressure', 'wind_speed']:
                if col in data.columns:
                    series = data[col]
                    # Check for reasonable ranges
                    if col == 'temperature':
                        valid = series.between(-50, 60)
                    elif col == 'humidity':
                        valid = series.between(0, 100)
                    elif col == 'pressure':
                        valid = series.between(900, 1100)
                    elif col == 'wind_speed':
                        valid = series.between(0, 100)
                    else:
                        valid = series.notna()
                    
                    valid_count += valid.sum()
            
            total_expected = total_points * len([c for c in ['temperature', 'humidity', 'pressure', 'wind_speed'] if c in data.columns])
            return (valid_count / total_expected * 100) if total_expected > 0 else 0
        
        elif kpi_id == "sensor_accuracy":
            # Simulate sensor accuracy based on data consistency
            accuracy_scores = []
            for col in ['temperature', 'humidity', 'pressure']:
                if col in data.columns:
                    series = data[col].dropna()
                    if len(series) > 10:
                        # Use coefficient of variation as inverse accuracy measure
                        cv = series.std() / series.mean() if series.mean() != 0 else 1
                        # Convert to accuracy score (lower CV = higher accuracy)
                        accuracy = max(0, 100 - cv * 50)
                        accuracy_scores.append(accuracy)
            
            return np.mean(accuracy_scores) if accuracy_scores else 85.0
        
        elif kpi_id == "response_time":
            # Simulate response time based on data frequency
            if 'timestamp' in data.columns and len(data) > 1:
                time_diffs = data['timestamp'].diff().dt.total_seconds().dropna()
                # Assume target is 1-minute intervals
                expected_interval = 60  # seconds
                avg_interval = time_diffs.mean()
                # Response time proportional to how close we are to expected interval
                response_time = abs(avg_interval - expected_interval) / expected_interval
                return min(response_time * 2, 10.0)  # Cap at 10 seconds
            return 1.0
        
        elif kpi_id == "geographical_coverage":
            # Simulate geographical coverage (could be based on active sensors)
            # For demo, assume we have good coverage
            return np.random.uniform(92, 98)
        
        elif kpi_id == "forecast_accuracy":
            # Simulate forecast accuracy based on data stability
            accuracy_base = 85.0
            if 'temperature' in data.columns:
                temp_series = data['temperature'].dropna()
                if len(temp_series) > 24:  # At least 24 hours
                    # More stable data = higher forecast accuracy
                    temp_std = temp_series.std()
                    # Normalize standard deviation impact
                    stability_factor = max(0, 10 - temp_std) / 10
                    accuracy_base += stability_factor * 10
            
            return min(accuracy_base, 98.0)
        
        elif kpi_id == "alert_effectiveness":
            # Simulate alert effectiveness
            return np.random.uniform(88, 95)
        
        elif kpi_id == "user_satisfaction":
            # Simulate user satisfaction (1-5 scale)
            base_satisfaction = 4.2
            # Could be influenced by data quality
            data_quality = self._calculate_individual_kpi("data_quality", data, period)
            satisfaction_bonus = (data_quality - 90) / 100  # Bonus for high data quality
            return min(max(base_satisfaction + satisfaction_bonus, 1.0), 5.0)
        
        else:
            return 0.0
    
    def _calculate_performance(self, value: float, target: float, unit: str) -> Dict[str, Any]:
        """Calculate performance metrics against target."""
        
        if value is None or target is None:
            return {"percentage": 0, "status": "unknown"}
        
        if unit == "seconds":  # Lower is better for response time
            performance_pct = (target / value * 100) if value > 0 else 0
            performance_pct = min(performance_pct, 100)  # Cap at 100%
        else:  # Higher is better for most metrics
            performance_pct = (value / target * 100) if target > 0 else 0
        
        # Determine status
        if performance_pct >= 100:
            status = "excellent"
        elif performance_pct >= 95:
            status = "good"
        elif performance_pct >= 90:
            status = "acceptable"
        elif performance_pct >= 80:
            status = "poor"
        else:
            status = "critical"
        
        return {
            "percentage": round(performance_pct, 2),
            "status": status,
            "variance": round(value - target, 2)
        }
    
    def _get_kpi_status(self, kpi_id: str, value: float) -> str:
        """Get status (green/yellow/red) for KPI."""
        
        thresholds = self.alert_thresholds.get(kpi_id, {})
        
        if not thresholds:
            return "green"  # No thresholds defined
        
        critical = thresholds.get("critical")
        warning = thresholds.get("warning")
        
        if kpi_id == "response_time":  # Lower is better
            if critical and value > critical:
                return "red"
            elif warning and value > warning:
                return "yellow"
            else:
                return "green"
        else:  # Higher is better for most KPIs
            if critical and value < critical:
                return "red"
            elif warning and value < warning:
                return "yellow"
            else:
                return "green"
    
    def _calculate_kpi_trend(self, kpi_id: str, current_value: float) -> Dict[str, Any]:
        """Calculate trend for KPI based on historical data."""
        
        history = self.kpi_history.get(kpi_id, [])
        
        if len(history) < 2:
            return {"direction": "stable", "change": 0, "change_percentage": 0}
        
        # Get last value
        last_value = history[-1]["value"]
        
        # Calculate change
        change = current_value - last_value
        change_pct = (change / last_value * 100) if last_value != 0 else 0
        
        # Determine direction
        if abs(change_pct) < 1:  # Less than 1% change
            direction = "stable"
        elif change_pct > 0:
            direction = "improving" if kpi_id != "response_time" else "worsening"
        else:
            direction = "worsening" if kpi_id != "response_time" else "improving"
        
        return {
            "direction": direction,
            "change": round(change, 2),
            "change_percentage": round(change_pct, 2)
        }
    
    def _check_kpi_alert(self, kpi_id: str, value: float) -> Optional[Dict[str, Any]]:
        """Check if KPI value triggers an alert."""
        
        status = self._get_kpi_status(kpi_id, value)
        
        if status in ["red", "yellow"]:
            return {
                "kpi": kpi_id,
                "severity": "critical" if status == "red" else "warning",
                "value": value,
                "message": f"{self.kpis[kpi_id]['name']} is {status}",
                "timestamp": datetime.now().isoformat()
            }
        
        return None
    
    def _generate_kpi_summary(self, kpis: Dict[str, Any]) -> Dict[str, Any]:
        """Generate summary of all KPIs."""
        
        summary = {
            "total_kpis": len(kpis),
            "status_distribution": {"green": 0, "yellow": 0, "red": 0},
            "performance_scores": [],
            "overall_health": "good"
        }
        
        for kpi_data in kpis.values():
            if "status" in kpi_data:
                status = kpi_data["status"]
                summary["status_distribution"][status] += 1
            
            if "performance" in kpi_data:
                perf_pct = kpi_data["performance"]["percentage"]
                summary["performance_scores"].append(perf_pct)
        
        # Calculate overall health
        if summary["performance_scores"]:
            avg_performance = np.mean(summary["performance_scores"])
            summary["average_performance"] = round(avg_performance, 2)
            
            if avg_performance >= 95:
                summary["overall_health"] = "excellent"
            elif avg_performance >= 90:
                summary["overall_health"] = "good"
            elif avg_performance >= 80:
                summary["overall_health"] = "acceptable"
            elif avg_performance >= 70:
                summary["overall_health"] = "poor"
            else:
                summary["overall_health"] = "critical"
        
        return summary
    
    def _update_kpi_history(self, kpi_results: Dict[str, Any]) -> None:
        """Update KPI historical data."""
        
        timestamp = kpi_results["calculation_timestamp"]
        
        for kpi_id, kpi_data in kpi_results["kpis"].items():
            if "value" in kpi_data and kpi_data["value"] is not None:
                if kpi_id not in self.kpi_history:
                    self.kpi_history[kpi_id] = []
                
                self.kpi_history[kpi_id].append({
                    "timestamp": timestamp,
                    "value": kpi_data["value"],
                    "status": kpi_data.get("status", "unknown")
                })
                
                # Keep only recent history
                max_points = self.config["dashboard_settings"]["max_history_points"]
                if len(self.kpi_history[kpi_id]) > max_points:
                    self.kpi_history[kpi_id] = self.kpi_history[kpi_id][-max_points:]
    
    def generate_business_report(self, data: pd.DataFrame, period: str = "daily") -> Dict[str, Any]:
        """Generate comprehensive business intelligence report."""
        
        report = {
            "report_timestamp": datetime.now().isoformat(),
            "period": period,
            "executive_summary": {},
            "kpi_analysis": {},
            "trends": {},
            "recommendations": [],
            "risk_assessment": {}
        }
        
        # Calculate KPIs
        kpi_results = self.calculate_kpis(data, period)
        report["kpi_analysis"] = kpi_results
        
        # Generate executive summary
        report["executive_summary"] = self._generate_executive_summary(kpi_results)
        
        # Analyze trends
        report["trends"] = self._analyze_business_trends()
        
        # Generate recommendations
        report["recommendations"] = self._generate_recommendations(kpi_results)
        
        # Risk assessment
        report["risk_assessment"] = self._assess_risks(kpi_results)
        
        return report
    
    def _generate_executive_summary(self, kpi_results: Dict[str, Any]) -> Dict[str, Any]:
        """Generate executive summary of business performance."""
        
        summary = kpi_results["summary"]
        
        # Key metrics
        key_metrics = {}
        for kpi_id in ["system_uptime", "data_quality", "forecast_accuracy"]:
            if kpi_id in kpi_results["kpis"]:
                kpi_data = kpi_results["kpis"][kpi_id]
                key_metrics[kpi_id] = {
                    "value": kpi_data.get("value"),
                    "status": kpi_data.get("status"),
                    "performance": kpi_data.get("performance", {}).get("percentage")
                }
        
        # Overall assessment
        overall_health = summary.get("overall_health", "unknown")
        avg_performance = summary.get("average_performance", 0)
        
        # Critical issues
        critical_issues = [alert for alert in kpi_results.get("alerts", []) if alert.get("severity") == "critical"]
        
        return {
            "overall_health": overall_health,
            "average_performance": avg_performance,
            "key_metrics": key_metrics,
            "critical_issues_count": len(critical_issues),
            "status_distribution": summary.get("status_distribution", {}),
            "performance_summary": f"System performing at {avg_performance:.1f}% of target levels"
        }
    
    def _analyze_business_trends(self) -> Dict[str, Any]:
        """Analyze business trends from historical data."""
        
        trends = {}
        
        for kpi_id, history in self.kpi_history.items():
            if len(history) >= 5:  # Need at least 5 points for trend analysis
                values = [point["value"] for point in history[-10:]]  # Last 10 points
                
                # Simple linear trend
                x = np.arange(len(values))
                slope = np.polyfit(x, values, 1)[0]
                
                # Trend classification
                if abs(slope) < 0.1:
                    trend_direction = "stable"
                elif slope > 0:
                    trend_direction = "improving" if kpi_id != "response_time" else "declining"
                else:
                    trend_direction = "declining" if kpi_id != "response_time" else "improving"
                
                trends[kpi_id] = {
                    "direction": trend_direction,
                    "slope": slope,
                    "recent_values": values,
                    "volatility": np.std(values) if len(values) > 1 else 0
                }
        
        return trends
    
    def _generate_recommendations(self, kpi_results: Dict[str, Any]) -> List[str]:
        """Generate business recommendations based on KPI analysis."""
        
        recommendations = []
        
        for kpi_id, kpi_data in kpi_results["kpis"].items():
            status = kpi_data.get("status", "green")
            performance = kpi_data.get("performance", {})
            
            if status == "red":
                if kpi_id == "data_quality":
                    recommendations.append("URGENT: Implement data validation and sensor maintenance program")
                elif kpi_id == "system_uptime":
                    recommendations.append("URGENT: Review system reliability and implement redundancy measures")
                elif kpi_id == "response_time":
                    recommendations.append("URGENT: Optimize system performance and reduce response latency")
                
            elif status == "yellow":
                if kpi_id == "sensor_accuracy":
                    recommendations.append("Consider sensor calibration and accuracy improvement initiatives")
                elif kpi_id == "forecast_accuracy":
                    recommendations.append("Review and enhance weather forecasting models")
        
        # Performance-based recommendations
        avg_performance = kpi_results["summary"].get("average_performance", 0)
        if avg_performance < 90:
            recommendations.append("Implement comprehensive performance improvement program")
        
        # Add general recommendations
        if not recommendations:
            recommendations.append("Continue monitoring KPIs and maintain current performance levels")
            recommendations.append("Consider setting more ambitious targets for continuous improvement")
        
        return recommendations
    
    def _assess_risks(self, kpi_results: Dict[str, Any]) -> Dict[str, Any]:
        """Assess business risks based on KPI performance."""
        
        risks = {
            "overall_risk_level": "low",
            "risk_factors": [],
            "mitigation_strategies": []
        }
        
        critical_count = kpi_results["summary"]["status_distribution"].get("red", 0)
        warning_count = kpi_results["summary"]["status_distribution"].get("yellow", 0)
        
        # Assess risk level
        if critical_count > 0:
            risks["overall_risk_level"] = "high"
        elif warning_count > 2:
            risks["overall_risk_level"] = "medium"
        
        # Identify specific risk factors
        for kpi_id, kpi_data in kpi_results["kpis"].items():
            if kpi_data.get("status") == "red":
                risks["risk_factors"].append(f"Critical {self.kpis[kpi_id]['name']} performance")
        
        # Mitigation strategies
        if risks["overall_risk_level"] != "low":
            risks["mitigation_strategies"] = [
                "Implement proactive monitoring and alerting",
                "Develop contingency plans for critical system failures",
                "Regular performance reviews and improvement initiatives",
                "Invest in system redundancy and backup capabilities"
            ]
        
        return risks
    
    def get_kpi_dashboard_data(self) -> Dict[str, Any]:
        """Get real-time dashboard data for KPI monitoring."""
        
        # Generate sample current data for dashboard
        current_data = self._generate_sample_data(100)  # Last 100 hours
        kpi_results = self.calculate_kpis(current_data, "daily")
        
        dashboard_data = {
            "timestamp": datetime.now().isoformat(),
            "kpis": {},
            "alerts": kpi_results.get("alerts", []),
            "trends": {},
            "summary": kpi_results.get("summary", {})
        }
        
        # Format KPIs for dashboard
        for kpi_id, kpi_data in kpi_results["kpis"].items():
            dashboard_data["kpis"][kpi_id] = {
                "name": kpi_data["name"],
                "value": kpi_data["value"],
                "unit": kpi_data["unit"],
                "status": kpi_data.get("status", "green"),
                "trend": kpi_data.get("trend", {}),
                "target": kpi_data["target"]
            }
        
        # Add trend data
        for kpi_id, history in self.kpi_history.items():
            if history:
                recent_values = [point["value"] for point in history[-24:]]  # Last 24 points
                dashboard_data["trends"][kpi_id] = {
                    "values": recent_values,
                    "timestamps": [point["timestamp"] for point in history[-24:]]
                }
        
        return dashboard_data
    
    def _generate_sample_data(self, hours: int) -> pd.DataFrame:
        """Generate sample weather data for KPI calculation."""
        
        timestamps = pd.date_range(start=datetime.now() - timedelta(hours=hours), 
                                 periods=hours, freq='H')
        
        # Generate realistic weather data
        temp_base = 20 + 8 * np.sin(2 * np.pi * np.arange(hours) / 24)
        temperature = temp_base + np.random.normal(0, 2, hours)
        
        humidity = 60 - 0.5 * (temperature - 20) + np.random.normal(0, 5, hours)
        humidity = np.clip(humidity, 10, 95)
        
        pressure = 1013.25 + np.random.normal(0, 5, hours)
        wind_speed = np.abs(5 + np.random.exponential(2, hours))
        
        return pd.DataFrame({
            'timestamp': timestamps,
            'temperature': temperature,
            'humidity': humidity,
            'pressure': pressure,
            'wind_speed': wind_speed
        })

async def main():
    """Main demonstration function."""
    
    print("💼 Business Intelligence - Step 8 Component Demonstration")
    print("=" * 60)
    
    try:
        # Initialize business intelligence system
        print("Initializing business intelligence system...")
        bi = BusinessIntelligence()
        print("✓ Business intelligence system initialized")
        
        # Generate sample data
        print("\nGenerating sample weather monitoring data...")
        data = bi._generate_sample_data(168)  # One week of data
        print(f"✓ Generated {len(data)} hours of monitoring data")
        
        # Calculate KPIs
        print("\n📊 Calculating Key Performance Indicators...")
        kpi_results = bi.calculate_kpis(data, "weekly")
        
        print(f"\n🎯 KPI Results Summary:")
        summary = kpi_results["summary"]
        print(f"  • Total KPIs monitored: {summary['total_kpis']}")
        print(f"  • Overall health: {summary['overall_health']}")
        print(f"  • Average performance: {summary.get('average_performance', 0):.1f}%")
        
        status_dist = summary["status_distribution"]
        print(f"  • Status distribution: Green={status_dist['green']}, Yellow={status_dist['yellow']}, Red={status_dist['red']}")
        
        # Show individual KPIs
        print(f"\n📈 Individual KPI Performance:")
        for kpi_id, kpi_data in kpi_results["kpis"].items():
            if "value" in kpi_data:
                status_icon = "🟢" if kpi_data["status"] == "green" else "🟡" if kpi_data["status"] == "yellow" else "🔴"
                value = kpi_data["value"]
                unit = kpi_data["unit"]
                target = kpi_data["target"]
                performance = kpi_data.get("performance", {}).get("percentage", 0)
                
                print(f"  {status_icon} {kpi_data['name']}: {value:.1f}{unit} (Target: {target}{unit}, Performance: {performance:.1f}%)")
        
        # Show alerts
        alerts = kpi_results.get("alerts", [])
        if alerts:
            print(f"\n🚨 Active Alerts ({len(alerts)}):")
            for alert in alerts:
                severity_icon = "🔥" if alert["severity"] == "critical" else "⚠️"
                print(f"  {severity_icon} {alert['message']} - Value: {alert['value']:.2f}")
        else:
            print(f"\n✅ No active alerts")
        
        # Generate business report
        print(f"\n📋 Generating Business Intelligence Report...")
        report = bi.generate_business_report(data, "weekly")
        
        exec_summary = report["executive_summary"]
        print(f"\n💼 Executive Summary:")
        print(f"  • Overall system health: {exec_summary['overall_health']}")
        print(f"  • Performance summary: {exec_summary['performance_summary']}")
        print(f"  • Critical issues: {exec_summary['critical_issues_count']}")
        
        # Show recommendations
        recommendations = report.get("recommendations", [])
        if recommendations:
            print(f"\n💡 Business Recommendations:")
            for i, rec in enumerate(recommendations[:5], 1):  # Show top 5
                print(f"  {i}. {rec}")
        
        # Risk assessment
        risk_assessment = report.get("risk_assessment", {})
        risk_level = risk_assessment.get("overall_risk_level", "unknown")
        print(f"\n⚖️ Risk Assessment: {risk_level.upper()} risk level")
        
        risk_factors = risk_assessment.get("risk_factors", [])
        if risk_factors:
            print(f"  Risk factors: {', '.join(risk_factors)}")
        
        # Dashboard preview
        print(f"\n📱 Dashboard Data Preview:")
        dashboard_data = bi.get_kpi_dashboard_data()
        dashboard_kpis = dashboard_data["kpis"]
        print(f"  • Dashboard KPIs: {len(dashboard_kpis)}")
        print(f"  • Active alerts: {len(dashboard_data['alerts'])}")
        print(f"  • Trend data available: {len(dashboard_data['trends'])} KPIs")
        
        print("\n✅ Step 8: Business Intelligence - COMPLETED!")
        print("\nBusiness Intelligence Features:")
        print("  ✓ Comprehensive KPI monitoring and calculation")
        print("  ✓ Performance tracking against targets")
        print("  ✓ Automated alert system with configurable thresholds")
        print("  ✓ Trend analysis and historical tracking")
        print("  ✓ Executive reporting and business summaries")
        print("  ✓ Risk assessment and mitigation strategies")
        print("  ✓ Real-time dashboard data preparation")
        print("  ✓ Business recommendations engine")
        
        return report
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        raise

if __name__ == "__main__":
    asyncio.run(main())
