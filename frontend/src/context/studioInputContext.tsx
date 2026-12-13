import { createContext, useContext } from "react";

interface StudioInputContextValue {
  file: File | null;
  setFile: (file: File | null) => void;
}

export const StudioInputContext = createContext<StudioInputContextValue | null>(null);

export function useStudioInput() {
  const value = useContext(StudioInputContext);
  if (!value) throw new Error("useStudioInput must be used inside StudioInputContext.Provider");
  return value;
}
