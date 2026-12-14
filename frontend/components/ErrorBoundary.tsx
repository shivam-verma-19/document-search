"use client";

import React, { ReactNode } from "react";

interface Props {
  children: ReactNode;
  fallback?: (error: Error, reset: () => void) => ReactNode;
}

interface State {
  hasError: boolean;
  error: Error | null;
}

export class ErrorBoundary extends React.Component<Props, State> {
  constructor(props: Props) {
    super(props);
    this.state = { hasError: false, error: null };
  }

  static getDerivedStateFromError(error: Error): State {
    return { hasError: true, error };
  }

  componentDidCatch() {
    console.error("Page rendering failed.");
  }

  reset = () => this.setState({ hasError: false, error: null });

  render() {
    if (this.state.hasError && this.state.error) {
      if (this.props.fallback) {
        return this.props.fallback(this.state.error, this.reset);
      }
      return (
        <div className="error-state" role="alert">
          <span className="eyebrow">Application error</span>
          <h2>The workspace could not be displayed.</h2>
          <p>The page encountered an unexpected error. Your session is still intact.</p>
          <button className="button button-primary" onClick={this.reset}>Try again</button>
        </div>
      );
    }
    return this.props.children;
  }
}
