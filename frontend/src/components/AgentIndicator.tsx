import React from 'react';
import { Bot, Heart, Users, Briefcase, User } from 'lucide-react';

interface AgentIndicatorProps {
  currentAgent: string;
  confidence: number;
}

export const AgentIndicator: React.FC<AgentIndicatorProps> = ({ currentAgent, confidence }) => {
  const getAgentIcon = (agent: string) => {
    switch (agent.toLowerCase()) {
      case 'friend':
        return <Heart className="h-5 w-5" />;
      case 'coach':
        return <Users className="h-5 w-5" />;
      case 'consultant':
        return <Briefcase className="h-5 w-5" />;
      case 'assistant':
        return <User className="h-5 w-5" />;
      default:
        return <Bot className="h-5 w-5" />;
    }
  };

  const getAgentColor = (agent: string) => {
    switch (agent.toLowerCase()) {
      case 'friend':
        return 'bg-pink-100 text-pink-800 border-pink-200';
      case 'coach':
        return 'bg-green-100 text-green-800 border-green-200';
      case 'consultant':
        return 'bg-blue-100 text-blue-800 border-blue-200';
      case 'assistant':
        return 'bg-purple-100 text-purple-800 border-purple-200';
      default:
        return 'bg-gray-100 text-gray-800 border-gray-200';
    }
  };

  const getConfidenceColor = (confidence: number) => {
    if (confidence >= 0.8) return 'text-green-600';
    if (confidence >= 0.6) return 'text-yellow-600';
    return 'text-red-600';
  };

  const formatConfidence = (confidence: number) => {
    return `${Math.round(confidence * 100)}%`;
  };

  if (!currentAgent) {
    return (
      <div className="bg-gray-50 border-b px-4 py-3">
        <div className="flex items-center justify-center text-gray-500">
          <Bot className="h-5 w-5 mr-2" />
          <span className="text-sm">No agent selected</span>
        </div>
      </div>
    );
  }

  return (
    <div className="bg-white border-b px-4 py-3 shadow-sm">
      <div className="flex items-center justify-between">
        <div className="flex items-center space-x-3">
          <div className={`flex items-center px-3 py-1.5 rounded-full border ${getAgentColor(currentAgent)}`}>
            {getAgentIcon(currentAgent)}
            <span className="ml-2 text-sm font-medium capitalize">
              {currentAgent}
            </span>
          </div>
          <div className="text-sm text-gray-600">
            is responding
          </div>
        </div>

        <div className="flex items-center space-x-2">
          <span className="text-xs text-gray-500">Confidence:</span>
          <span className={`text-sm font-medium ${getConfidenceColor(confidence)}`}>
            {formatConfidence(confidence)}
          </span>
        </div>
      </div>
    </div>
  );
};