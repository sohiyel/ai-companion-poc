import { useState } from 'react';
import { ChatPanel } from './components/ChatPanel';
import { FactsPanel } from './components/FactsPanel';
import { ConversationList } from './components/ConversationList';
import { ContextPanel } from './components/ContextPanel';
import { AgentIndicator } from './components/AgentIndicator';
import { Settings, List } from 'lucide-react';
import type { RetrievedContext } from './services/types';

function App() {
  const [userId, setUserId] = useState('test-user-123');
  const [currentAgent, setCurrentAgent] = useState('');
  const [routingConfidence, setRoutingConfidence] = useState(0);
  const [showSettings, setShowSettings] = useState(false);
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [retrievedContext, setRetrievedContext] = useState<RetrievedContext | null>(null);
  const [showContext, setShowContext] = useState(false);

  const handleAgentChange = (agent: string, confidence: number) => {
    setCurrentAgent(agent);
    setRoutingConfidence(confidence);
  };

  const handleConversationSelect = (newConversationId: string | null) => {
    setConversationId(newConversationId);
    setRetrievedContext(null); // Clear context when switching conversations
  };

  const handleConversationIdChange = (newConversationId: string) => {
    setConversationId(newConversationId);
  };

  const handleRetrievedContextChange = (context: RetrievedContext | null) => {
    setRetrievedContext(context);
  };

  return (
    <div className="h-screen bg-gray-100 flex flex-col">
      {/* Header */}
      <header className="bg-white border-b shadow-sm">
        <div className="px-6 py-4">
          <div className="flex items-center justify-between">
            <h1 className="text-2xl font-bold text-gray-800">
              AI Companion Test Interface
            </h1>
            <div className="flex items-center space-x-2">
              <button
                onClick={() => setShowContext(!showContext)}
                className={`px-3 py-2 text-sm rounded-md transition-colors ${
                  showContext
                    ? 'bg-blue-600 text-white'
                    : 'text-gray-600 hover:bg-gray-100'
                }`}
                title={showContext ? 'Show Facts' : 'Show Context'}
              >
                <List className="h-4 w-4" />
              </button>
              <button
                onClick={() => setShowSettings(!showSettings)}
                className="p-2 text-gray-600 hover:text-gray-800 hover:bg-gray-100 rounded-md transition-colors"
              >
                <Settings className="h-5 w-5" />
              </button>
            </div>
          </div>

          {/* Settings Panel */}
          {showSettings && (
            <div className="mt-4 p-4 bg-gray-50 rounded-lg border">
              <div className="flex items-center space-x-4">
                <label htmlFor="userId" className="text-sm font-medium text-gray-700">
                  User ID:
                </label>
                <input
                  id="userId"
                  type="text"
                  value={userId}
                  onChange={(e) => setUserId(e.target.value)}
                  className="px-3 py-1 border border-gray-300 rounded-md text-sm focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-transparent"
                  placeholder="Enter user ID for testing"
                />
                <div className="text-sm text-gray-500">
                  Change this to test different users
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Agent Indicator */}
        <AgentIndicator currentAgent={currentAgent} confidence={routingConfidence} />
      </header>

      {/* Main Content */}
      <div className="flex-1 flex overflow-hidden">
        {/* Conversation List - Left Sidebar */}
        <div className="w-64 flex-shrink-0">
          <ConversationList
            userId={userId}
            currentConversationId={conversationId}
            onConversationSelect={handleConversationSelect}
          />
        </div>

        {/* Chat Panel - Center */}
        <div className="flex-1 bg-white border-r flex flex-col overflow-hidden">
          <div className="bg-gray-50 px-4 py-3 border-b flex-shrink-0">
            <h2 className="text-lg font-semibold text-gray-800">Chat with AI</h2>
            <p className="text-sm text-gray-600">
              {conversationId ? 'Continue your conversation' : 'Start a new conversation'}
            </p>
          </div>
          <ChatPanel
            userId={userId}
            conversationId={conversationId}
            onAgentChange={handleAgentChange}
            onConversationIdChange={handleConversationIdChange}
            onRetrievedContextChange={handleRetrievedContextChange}
          />
        </div>

        {/* Facts/Context Panel - Right Side */}
        <div className="w-[24rem] max-w-[24rem] flex-none bg-white flex flex-col overflow-hidden">
          {showContext ? (
            <ContextPanel context={retrievedContext} />
          ) : (
            <FactsPanel userId={userId} retrievedContext={retrievedContext} />
          )}
        </div>
      </div>

      {/* Footer */}
      <footer className="bg-white border-t px-6 py-3">
        <div className="flex items-center justify-between text-sm text-gray-600">
          <div>
            AI Companion Testing Interface - User: <strong>{userId}</strong>
          </div>
          <div>
            Backend: <span className="text-blue-600">http://localhost:8000</span>
          </div>
        </div>
      </footer>
    </div>
  );
}

export default App;
