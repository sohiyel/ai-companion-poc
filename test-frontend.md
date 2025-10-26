# Frontend Testing Instructions

## Prerequisites
1. Make sure you have an `.env` file with your OpenAI API key
2. The backend should be running and accessible

## Quick Development Test
```bash
# Start just the frontend in development mode
cd frontend
npm run dev
```
This will start the frontend on http://localhost:3000 with hot reload.

## Full Docker Test
```bash
# Build and start all services
docker-compose up --build

# Or start in detached mode
docker-compose up --build -d
```

Services will be available at:
- Frontend: http://localhost:3000
- Backend API: http://localhost:8000
- Backend Docs: http://localhost:8000/docs

## Testing the Interface

1. **Open the frontend** at http://localhost:3000
2. **Check the agent indicator** at the top (should show "No agent selected" initially)
3. **Set a User ID** by clicking the Settings gear icon and changing the User ID
4. **Send a test message** like "Hello, I'm John and I love programming"
5. **Check the agent response** - the agent indicator should update to show which agent responded
6. **Click the Refresh button** in the Facts panel to see extracted facts
7. **Continue the conversation** to see how facts accumulate

## Expected Behavior

- Chat messages appear on the left side
- Agent indicator shows which agent is responding
- Facts panel on the right shows extracted information with confidence scores
- Facts refresh manually when you click the refresh button

## Troubleshooting

If the frontend can't connect to the backend:
1. Check that backend is running on port 8000
2. Check browser console for CORS or network errors
3. Verify the API base URL in frontend/.env

If Docker build fails:
1. Make sure you have sufficient disk space
2. Try `docker system prune` to clean up old containers
3. Check the Docker logs: `docker-compose logs frontend`