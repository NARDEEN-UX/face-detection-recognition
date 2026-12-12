import { createContext, useContext } from "react";
import type { Box } from "../types/phase1";

export interface DatasetReference {
  box: Box;
  cropUrl?: string | null;
}

export const GroundTruthContext = createContext<DatasetReference | null>(null);

export function useGroundTruth() {
  return useContext(GroundTruthContext);
}
