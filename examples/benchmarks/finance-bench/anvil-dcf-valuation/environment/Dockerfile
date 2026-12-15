FROM python:3.12-slim
USER agent
RUN chown -R agent:agent /home/agent   # agent owns parent dir
WORKDIR /home/agent/workspace
# MCP server stores Drive & Outlook state under /opt/atlas-finance
VOLUME ["/opt/atlas-finance/workspace"]
