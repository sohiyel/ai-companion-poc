# AI Companion Frontend

Modern React + TypeScript + Vite web interface for testing and interacting with the AI Companion system.

## Features

- **Split-Panel Interface**: Chat on the left, extracted facts on the right
- **Real-time Agent Indicator**: Shows which agent is currently handling the conversation
- **Fact Management**: View extracted facts with confidence scores, filter by minimum confidence
- **Responsive Design**: Clean, modern UI with Tailwind CSS
- **Type-Safe**: Full TypeScript implementation with strict mode

## Tech Stack

- **React 18** with functional components and hooks
- **TypeScript** for type safety
- **Vite** for fast development and builds
- **Tailwind CSS** for styling
- **Lucide React** for icons
- **Axios** for API communication

## Project Structure

```
frontend/
├── src/
│   ├── components/
│   │   ├── ChatPanel.tsx        # Left panel: chat interface
│   │   ├── FactsPanel.tsx       # Right panel: extracted facts
│   │   └── AgentIndicator.tsx   # Shows active agent
│   ├── services/
│   │   ├── api.ts               # API service layer
│   │   └── types.ts             # TypeScript type definitions
│   ├── App.tsx                  # Main application layout
│   ├── main.tsx                 # Application entry point
│   └── index.css                # Global styles (Tailwind)
├── public/                      # Static assets
├── index.html                   # HTML template
├── vite.config.ts              # Vite configuration
├── tsconfig.json               # TypeScript configuration
├── tailwind.config.js          # Tailwind CSS configuration
└── package.json                # Dependencies and scripts
```

## Getting Started

### Prerequisites

- Node.js 18+ and npm
- Backend API running on http://localhost:8000

### Installation

```bash
# Install dependencies
npm install

# Start development server
npm run dev
```

The frontend will be available at http://localhost:3000

### Build for Production

```bash
# Create production build
npm run build

# Preview production build
npm run preview
```

## Components

### App.tsx

Main application component that manages:
- User ID state for testing different users
- Agent routing state
- Layout with header, main content (split panels), and footer
- Settings panel for changing user ID

### ChatPanel.tsx

Left panel component featuring:
- Message history display (user and assistant messages)
- Input field with send button
- Auto-scroll to latest message
- Loading indicator during API calls
- Error handling

### FactsPanel.tsx

Right panel component featuring:
- Extracted facts display with confidence scores
- Refresh button to fetch latest facts
- Confidence filter (10%, 30%, 50%, 70%, 90%)
- Fact details: type, category, key, value, extraction count, last updated
- Color-coded confidence indicators:
  - Green: 80-100% (high confidence)
  - Yellow: 60-79% (medium confidence)
  - Red: Below 60% (low confidence)

### AgentIndicator.tsx

Agent routing indicator showing:
- Currently selected agent (friend, coach, consultant, assistant)
- Routing confidence score
- Color-coded visual feedback

## API Integration

The frontend communicates with the backend through a service layer (`src/services/api.ts`):

### Endpoints

- `POST /chat` - Send chat message
- `GET /users/{user_id}/facts` - Get user facts with optional confidence filter

### Type Safety

All API requests and responses are fully typed using TypeScript interfaces defined in `src/services/types.ts`:

```typescript
interface ChatRequest {
  message: string;
  user_id: string;
  conversation_id?: string;
}

interface ChatResponse {
  response: string;
  conversation_id: string;
  selected_agent: string;
  routing_confidence: number;
}

interface UserFact {
  type: string;
  category: string | null;
  key: string;
  value: string;
  confidence: number;
  last_updated: string;
  extraction_count: number;
}
```

## Styling

The application uses Tailwind CSS for styling with a clean, modern design:

- **Color Scheme**: Blue primary, gray neutrals
- **Layout**: Flexbox-based responsive layout
- **Components**: Consistent padding, borders, and shadows
- **Typography**: Clear hierarchy with appropriate font sizes

## Development

### Available Scripts

```bash
# Start development server with HMR
npm run dev

# Build for production
npm run build

# Preview production build
npm run preview

# Lint code
npm run lint
```

### Code Style

- Functional components with TypeScript
- React hooks for state management
- Explicit typing for all props and state
- Service layer for API calls
- Clean component separation

## Recent Fixes

### Panel Header Overlap Fix (2025-09-30)

Fixed an issue where the FactsPanel header (refresh button and fact count) would disappear under the main header when chat became long:

- Added `overflow-hidden` to panel containers
- Added `flex-shrink-0` to both chat and facts panel headers
- Ensures headers remain visible regardless of content length

**Files Changed:**
- `src/App.tsx`: Lines 65, 66, 76
- `src/components/FactsPanel.tsx`: Line 49

## Environment Variables

Create a `.env` file for custom configuration:

```env
VITE_API_URL=http://localhost:8000
```

## Browser Support

- Chrome/Edge (latest)
- Firefox (latest)
- Safari (latest)

## Troubleshooting

### Backend Connection Issues

If you can't connect to the backend:
1. Ensure backend is running on port 8000
2. Check CORS settings in backend
3. Verify API URL in `src/services/api.ts`

### Build Errors

If you encounter build errors:
1. Delete `node_modules` and `package-lock.json`
2. Run `npm install` again
3. Clear Vite cache: `rm -rf node_modules/.vite`

## Future Improvements

- [ ] Real-time updates using WebSockets
- [ ] Fact editing and deletion
- [ ] Export facts to JSON/CSV
- [ ] Dark mode support
- [ ] Mobile-responsive design improvements
- [ ] Message search and filtering
- [ ] Conversation history management

## License

MIT